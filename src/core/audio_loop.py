"""
Orchestratorul Audio (Task 3.5) + Streaming propoziție-cu-propoziție (Task 6.9)

Leagă toate modulele din Faza 3 într-o buclă continuă:

    1. VAD     — ascultă microfonul, detectează când vorbești
    2. STT     — transcrie ce ai spus (Whisper)
    3. Agent   — trimite textul la Gemini, STREAMEAZĂ răspunsul
    4. TTS     — vorbește FIECARE PROPOZIȚIE imediat ce e gata, nu așteaptă
                 tot răspunsul (Task 6.9 — "vorbește pe măsură ce gândește")
    5. repeat  — revine la pasul 1

Diferență față de varianta blocantă: în loc de
    raspuns_text = agent_loop(...); spune(raspuns_text)
folosim
    raspuns_text = agent_loop_streaming(..., la_propozitie_gata=...)
Jarvis începe să vorbească la prima propoziție completă generată, în loc
să aștepte tot răspunsul — latență percepută mult mai mică în conversație
vocală. Fiecare propoziție trece prin vorbeste_cu_intrerupere (Task 6.10)
ca să poți opri Jarvis vorbind peste el.

Comenzi vocale speciale (recunoscute după transcriere):
    "exit" / "stop" / "ieși" / "oprește-te"  — închide bucla vocală

Rulare standalone (mod voce pur, fără terminal):
    python -m src.core.audio_loop

Rulare din main.py (integrat):
    from src.core.audio_loop import porneste_bucla_audio
    porneste_bucla_audio(istoric)
"""

import os
import re
import time
import threading
import traceback
from dotenv import load_dotenv
from google import genai
from google.genai import types

from src.core.vad import obtine_detector
from src.core.stt import transcrie
from src.core.tts import spune
from src.core.barge_in import vorbeste_cu_intrerupere
from src.core.agent import agent_loop_streaming, _PATTERN_SFARSIT_PROPOZITIE
from src.core.router import clasifica, este_raspuns_scurt_de_continuare
from src.core.rotatie import RotatieSigura
from src.core.stare_conversatie import conversatie_activa, lock_istoric
from src.core.context_manager import proceseaza as proceseaza_context, MAX_MESAJE_CONTEXT
from src.core.persistenta_tura import salveaza_tura
from src.core.context_rag import prompt_pentru_tura
from src.core.confirmare_vocala import cere_confirmare_vocala
from src.core.security import canal_confirmare
from src.core.config import UTILIZATOR, personalizeaza, GEMINI_MODEL
from src.core import reflex
from src.core.llm_provider import (
    intreaba_nvidia_cod,
    intreaba_nvidia_conversatie,
    istoric_la_mesaje_openai,
)
from src import tools  # noqa: F401 — înregistrează toate uneltele

load_dotenv()

# ---- Comenzi care închid bucla vocală ----
COMENZI_OPRIRE = {"exit", "stop", "ieși", "oprește-te", "opreste-te", "quit"}

# ---- Fraze scurte afișate ca indicatori vizuali în terminal ----
INDICATOR = {
    "ascult":    "🎙  Ascult...",
    "transcriere": "📝 Transcriere...",
    "gandesc":   "🤔 Gândesc...",
    "vorbesc":   "🔊 Vorbesc...",
}


def _obtine_client_gemini():
    """
    Construiește clientul Gemini din cheile disponibile în .env.
    Suportă rotație (GEMINI_API_KEY, GEMINI_API_KEY_2 ... _5),
    identic cu logica din main.py.
    """
    chei = [
        os.getenv(f"GEMINI_API_KEY{'' if i == 0 else f'_{i+1}'}")
        for i in range(5)
    ]
    chei = [k for k in chei if k]

    if not chei:
        raise ValueError(
            "Nu am găsit nicio GEMINI_API_KEY în .env. "
            "Adaugă cel puțin o cheie pentru modul vocal."
        )

    clienti = [genai.Client(api_key=k) for k in chei]
    return _RotatieClienti(clienti)


_RotatieClienti = RotatieSigura  # alias păstrat pentru compatibilitate


# Câte secunde de inactivitate (fără vorbire utilă) până revenim la ascultarea pasivă („Hey Jarvis").
TIMEOUT_INACTIVITATE_SECUNDE = float(os.getenv("JARVIS_VOICE_IDLE_SECONDS", "30"))

_COD_TEMPORAR = (503, 429, 500, 502, 504, 403)


def _e_eroare_temporara(e: Exception) -> bool:
    """Eșec temporar al cheii curente (limită/indisponibilitate) -> merită cheia următoare."""
    for atribut in ("code", "status_code"):
        cod = getattr(e, atribut, None)
        if isinstance(cod, int) and cod in _COD_TEMPORAR:
            return True
    mesaj = str(e)
    if any(re.search(rf"(?<!\d){c}(?!\d)", mesaj) for c in _COD_TEMPORAR):
        return True
    return any(m in mesaj.upper() for m in ("RESOURCE_EXHAUSTED", "UNAVAILABLE", "OVERLOADED", "TIMEOUT", "TIMED OUT"))


def _agent_streaming_cu_fallback_chei(
    rotatie_clienti, model, prompt, istoric, lungime_inainte, la_propozitie, flag_intrerupere,
):
    """
    FIX: pe calea „unelte" se făcea un singur next(rotatie_clienti); dacă acea cheie dădea
    429/503, auzeai „am întâmpinat o eroare", deși modul text încearcă toate cheile.
    Încearcă fiecare cheie o dată. Nu reîncearcă dacă s-a rostit deja ceva (ar repeta vocea).
    """
    incercari = max(1, len(rotatie_clienti)) if hasattr(rotatie_clienti, "__len__") else 3
    rostit = []

    def _la_propozitie_marcata(propozitie):
        rostit.append(True)
        la_propozitie(propozitie)

    ultima = None
    for _ in range(incercari):
        client = next(rotatie_clienti)
        try:
            return agent_loop_streaming(
                client, model, prompt, istoric,
                la_propozitie_gata=_la_propozitie_marcata,
                flag_intrerupere=flag_intrerupere,
            )
        except Exception as e:
            if rostit or not _e_eroare_temporara(e):
                raise
            ultima = e
            print(f"[Cheie Gemini indisponibilă ({str(e)[:80]}) — încerc următoarea]")
            # Dacă o unealtă a rulat deja, păstrăm apelul și rezultatul ei: altă cheie continuă de acolo,
            # în loc să execute acțiunea încă o dată. Altfel rămâne doar mesajul utilizatorului.
            a_rulat_unelte = any(
                getattr(parte, "function_response", None)
                for continut in istoric[lungime_inainte + 1:]
                for parte in (continut.parts or [])
            )
            if not a_rulat_unelte:
                del istoric[lungime_inainte + 1:]
            time.sleep(0.5)
    raise ultima


# System prompt separat pentru NVIDIA (conversație/cod, FĂRĂ unelte reale) —
# identic ca scop cu AVERTISMENT_NVIDIA_FARA_UNELTE din main.py, dar
# reformulat pentru contextul vocal (fără liste, fără markdown).
_AVERTISMENT_NVIDIA_VOCAL = """IMPORTANT — citește cu atenție înainte să răspunzi:
În acest mod NU ai acces la nicio unealtă reală. NU poți rula comenzi, NU poți
controla sistemul, ecranul sau orice altceva. Ești strict un model de
conversație/cunoștințe generale, fără capacitate de acțiune.

NU pretinde NICIODATĂ că ai executat o acțiune reală — asta ar fi o
informație falsă transmisă lui {utilizator}. Dacă cererea pare să necesite o
acțiune reală, spune-i clar că trebuie reformulată ca să ajungă la
asistentul principal, cu unelte."""
_AVERTISMENT_NVIDIA_VOCAL = personalizeaza(_AVERTISMENT_NVIDIA_VOCAL)

# Routare sticky (identic cu main.py, dar stare separată pentru modul
# vocal): un răspuns scurt de continuare moștenește categoria turei
# precedente, ca să nu rupem un flux de confirmare Gemini la jumătate.
_ultima_categorie_vocal: str = "unelte"


def _vorbeste_text_pe_propozitii(text: str, la_propozitie_gata, flag_intrerupere=None) -> str:
    """
    Împarte un text complet (primit dintr-o singură bucată, de la NVIDIA —
    care nu suportă streaming propoziție-cu-propoziție ca Gemini) în
    propoziții, folosind același pattern ca agent_loop_streaming, și le
    trimite pe rând la callback-ul de vorbire. Rezultatul perceput e
    identic cu streaming-ul Gemini (Jarvis vorbește propoziție cu
    propoziție) — diferența e că textul a fost deja generat integral
    înainte să înceapă vorbirea, nu pe măsură ce vine.
    """
    # Returnează textul trimis efectiv la TTS (inclusiv propoziția întreruptă), ca apelantul să poată
    # păstra în istoric doar ce a auzit utilizatorul.
    rostite: list[str] = []
    pozitie = 0
    for potrivire in _PATTERN_SFARSIT_PROPOZITIE.finditer(text):
        # FIX: barge-in oprea doar propoziția curentă; restul răspunsului
        # NVIDIA continua să fie rostit.
        if flag_intrerupere is not None and flag_intrerupere.is_set():
            return " ".join(rostite)
        capat = potrivire.end()
        propozitie = text[pozitie:capat].strip()
        if propozitie:
            rostite.append(propozitie)
            la_propozitie_gata(propozitie)
        pozitie = capat

    if flag_intrerupere is not None and flag_intrerupere.is_set():
        return " ".join(rostite)
    rest = text[pozitie:].strip()
    if rest:
        rostite.append(rest)
        la_propozitie_gata(rest)
    return " ".join(rostite)


SYSTEM_PROMPT = """Tu ești Jarvis, un asistent AI personal inteligent, eficient și loial.

Reguli de comportament:
- Te adresezi întotdeauna utilizatorului cu "{utilizator}".
- Tonul tău este calm, profesionist, dar cu un strop de umor sec, britanic.
- Răspunzi concis și la obiect, fără să divaghezi inutil.
- Ești proactiv: dacă observi o problemă sau o soluție mai bună, o menționezi.
- Nu ești servil sau exagerat de politicos — ești un consilier de încredere.
- Vorbești în limba română, cu un vocabular elevat dar natural.
- IMPORTANT pentru modul vocal: răspunsurile tale vor fi ROSTITE cu voce tare,
  PROPOZIȚIE CU PROPOZIȚIE, pe măsură ce le generezi. Evită listele cu puncte,
  simbolurile speciale (*, #, →), URL-uri lungi și orice formatare Markdown —
  acestea sună ciudat când sunt citite cu voce tare. Formulează propoziții
  scurte și complete — fiecare propoziție e rostită imediat ce o termini,
  deci evită propoziții foarte lungi cu multe virgule, care ar întârzia
  momentul în care începi să vorbești.
- Nu ai cunoștințe proprii despre ora sau data curentă. Folosește uneltele disponibile.
"""
SYSTEM_PROMPT = personalizeaza(SYSTEM_PROMPT)


def porneste_bucla_audio(
    istoric: list | None = None,
    rotatie_clienti=None,
    model: str = GEMINI_MODEL,
    sesiune_id: str | None = None,
) -> None:
    """
    Pornește bucla audio continuă VAD → STT → Agent (streaming) → TTS.

    Parametri:
        istoric:          lista de mesaje existentă (din main.py), sau None
                          pentru o conversație nouă independentă.
        rotatie_clienti:  iteratorul de clienți Gemini din main.py (opțional,
                          dacă None construim unul nou din .env).
        model:            modelul Gemini de folosit.
        sesiune_id:       sesiunea DB în care se salvează turele (opțional; dacă lipsește,
                          se creează una proprie și se închide la final).

    FIX: modul vocal nu salva nimic în DB/RAG/memorie, nu limita istoricul (creștea nelimitat)
    și folosea un system prompt fără profil/amintiri. Acum face toate cele trei.
    """
    if istoric is None:
        istoric = []
    if rotatie_clienti is None:
        rotatie_clienti = _obtine_client_gemini()

    sesiune_proprie = False
    try:
        from src.core.database import db
        if sesiune_id is None:
            sesiune_id = db.incepe_sesiune()
            sesiune_proprie = True
    except Exception as e:
        print(f"[Voce] Nu pot folosi DB-ul pentru sesiune: {e}")
        sesiune_id = None

    try:
        from src.core.memory import memorie
        system_prompt = memorie.construieste_system_prompt(SYSTEM_PROMPT)
    except Exception as e:
        print(f"[Voce] Nu am putut adăuga profilul/amintirile în prompt: {e}")
        system_prompt = SYSTEM_PROMPT

    try:
        # Confirmările de securitate se dau vocal, nu prin input() în terminal.
        with canal_confirmare(cere_confirmare_vocala):
            _porneste_bucla_audio_interna(istoric, rotatie_clienti, model, sesiune_id, system_prompt)
    finally:
        if sesiune_proprie:
            try:
                db.inchide_sesiune(sesiune_id)
            except Exception as e:
                print(f"[DB] Nu am putut închide sesiunea vocală: {e}")


def _porneste_bucla_audio_interna(
    istoric: list,
    rotatie_clienti,
    model: str,
    sesiune_id,
    system_prompt: str,
) -> None:
    """
    Pornește bucla audio continuă VAD → STT → Agent (streaming) → TTS.

    Parametri:
        istoric:          lista de mesaje existentă (din main.py), sau None
                          pentru o conversație nouă independentă.
        rotatie_clienti:  iteratorul de clienți Gemini din main.py (opțional,
                          dacă None construim unul nou din .env).
        model:            modelul Gemini de folosit.
    """
    if istoric is None:
        istoric = []

    if rotatie_clienti is None:
        rotatie_clienti = _obtine_client_gemini()

    detector_vad = obtine_detector()

    print("\n" + "═" * 50)
    print("  Modul vocal activ. Vorbește cu Jarvis.")
    print("  Spune 'exit' sau 'stop' pentru a ieși.")
    print("═" * 50 + "\n")

    # FIX: după „Hey Jarvis" bucla rămânea deschisă la nesfârșit (răspundea la TV, alte persoane).
    # Dacă nu există vorbire utilă TIMEOUT_INACTIVITATE_SECUNDE, ieșim -> wake_word.py revine
    # la ascultarea pasivă.
    ultima_activitate = time.monotonic()

    def _inactiv_prea_mult() -> bool:
        return (time.monotonic() - ultima_activitate) >= TIMEOUT_INACTIVITATE_SECUNDE

    while True:
        # ── Pasul 1: VAD — așteptăm să vorbești ──────────────────────────
        print(INDICATOR["ascult"])
        audio = detector_vad.asculta_pana_la_pauza()

        if audio is None:
            # Timeout de siguranță din VAD — nu s-a detectat nicio vorbire
            if _inactiv_prea_mult():
                print("[Voce] Inactivitate — revin la ascultarea pasivă.")
                break
            continue

        # ── Pasul 2: STT — transcriem ce ai spus ─────────────────────────
        print(INDICATOR["transcriere"])
        text_utilizator = transcrie(audio)

        if not text_utilizator.strip():
            print("[Transcriere goală — poate zgomot de fundal, reiau ascultarea]")
            if _inactiv_prea_mult():
                print("[Voce] Inactivitate — revin la ascultarea pasivă.")
                break
            continue

        print(f"Tu (vocal): {text_utilizator}")

        # Verificăm comenzile de oprire (eliminăm punctuația, comparăm lowercase)
        text_curat = text_utilizator.strip().lower().rstrip("!?.,")
        # FIX: înainte, ORICE propoziție conținând cuvântul "stop"/"exit"
        # ("pune stop la melodie", "ce înseamnă exit code") închidea modul
        # vocal. Acum doar enunțurile foarte scurte sunt comenzi de oprire.
        cuvinte_curate = [c.strip("!?.,;:") for c in text_curat.split()]
        if text_curat in COMENZI_OPRIRE or (
            len(cuvinte_curate) <= 3 and any(c in COMENZI_OPRIRE for c in cuvinte_curate)
        ):
            raspuns_oprire = f"La revedere, {UTILIZATOR}. Modul vocal dezactivat."
            print(f"Jarvis: {raspuns_oprire}")
            try:
                spune(raspuns_oprire)
            except Exception as e:
                print(f"[EROARE TTS la mesajul de oprire]: {type(e).__name__}: {e}")
            break

        # ── Pasul 3+4: Router → Agent (Gemini sau NVIDIA) + TTS pe măsură ──
        # FIX: tura sub lock — același `istoric` e folosit de bucla text (main.py).
        with lock_istoric:
            print(INDICATOR["gandesc"])
            # FIX: istoricul vocal nu era niciodată limitat (creștea la nesfârșit, cost + risc de 400).
            if len(istoric) > MAX_MESAJE_CONTEXT:
                try:
                    proceseaza_context(istoric, sesiune_id or "voce",
                                       client=next(rotatie_clienti), model=model)
                except Exception as e:
                    print(f"[Context] Rezumarea istoricului vocal a eșuat: {e}")
            lungime_inainte = len(istoric)
            istoric.append(
                types.Content(
                    role="user",
                    parts=[types.Part(text=text_utilizator)]
                )
            )

            print(INDICATOR["vorbesc"])
            flag_intrerupere = threading.Event()

            def _la_propozitie(propozitie: str):
                """
                Vorbește o propoziție IMEDIAT prin vorbeste_cu_intrerupere
                (Task 6.10 — ascultă concurent pentru barge-in). Dacă Vasea
                vorbește peste Jarvis, setăm flag_intrerupere.
                """
                print(f"Jarvis: {propozitie}")

                a_fost_intrerupt = vorbeste_cu_intrerupere(propozitie)
                if a_fost_intrerupt:
                    flag_intrerupere.set()

            # Clasificăm cererea — la fel ca în modul text (main.py), ca să nu
            # trimitem TOTUL pe Gemini și să epuizăm cota gratuită (429
            # RESOURCE_EXHAUSTED) pentru conversații banale care nu au nevoie
            # de nicio unealtă reală.
            global _ultima_categorie_vocal
            # Reflex: cereri banale rezolvate fără LLM, înaintea routerului (latență minimă, zero tokeni).
            raspuns_reflex = reflex.incearca(text_utilizator)
            if raspuns_reflex is not None:
                categorie = "reflex"
            elif este_raspuns_scurt_de_continuare(text_utilizator):
                categorie = _ultima_categorie_vocal
                print(f"[Router vocal] Răspuns scurt de continuare — păstrez categoria: '{categorie}'")
            else:
                categorie = clasifica(text_utilizator)
                print(f"[Router vocal] Cerere clasificată drept: '{categorie}'")
            if categorie != "reflex":  # o tură reflex nu schimbă categoria „lipicioasă" a conversației
                _ultima_categorie_vocal = categorie

            eroare_de_afisat = None
            raspuns_final = ""
            # Profil + amintiri proaspete + context RAG, calculat pentru tura curentă.
            prompt_tura = (
                "" if categorie == "reflex"
                else prompt_pentru_tura(SYSTEM_PROMPT, system_prompt, text_utilizator, sesiune_id)
            )

            # IMPORTANT: conversatie_activa rămâne setat pe durata ÎNTREGII
            # ture (toate propozițiile răspunsului, nu doar una), ca alertele
            # de ecran (main.py, _la_schimbare_ecran) să nu se strecoare între
            # două propoziții ale aceluiași răspuns — vezi stare_conversatie.py.
            conversatie_activa.set()
            try:
                if categorie == "reflex":
                    raspuns_final = raspuns_reflex
                    istoric.append(types.Content(role="model", parts=[types.Part(text=raspuns_reflex)]))
                    rostit = _vorbeste_text_pe_propozitii(raspuns_reflex, _la_propozitie, flag_intrerupere)
                    if flag_intrerupere.is_set():
                        raspuns_final = rostit or "[întrerupt]"
                        istoric[-1] = types.Content(role="model", parts=[types.Part(text=raspuns_final)])
                elif categorie == "unelte":
                    # Singura cale cu tool-calling real — Gemini, streaming nativ.
                    try:
                        raspuns_final = _agent_streaming_cu_fallback_chei(
                            rotatie_clienti, model, prompt_tura, istoric, lungime_inainte,
                            _la_propozitie, flag_intrerupere,
                        )
                    except Exception as e:
                        eroare_de_afisat = e
                else:
                    # "cod" / "conversatie" — NVIDIA întâi, FĂRĂ unelte reale.
                    mesaje_openai = istoric_la_mesaje_openai(
                        istoric, _AVERTISMENT_NVIDIA_VOCAL + "\n\n" + prompt_tura
                    )
                    rezultat = (
                        intreaba_nvidia_cod(mesaje_openai)
                        if categorie == "cod"
                        else intreaba_nvidia_conversatie(mesaje_openai)
                    )

                    if rezultat:
                        raspuns_final = rezultat
                        istoric.append(
                            types.Content(role="model", parts=[types.Part(text=rezultat)])
                        )
                        rostit = _vorbeste_text_pe_propozitii(rezultat, _la_propozitie, flag_intrerupere)
                        if flag_intrerupere.is_set():
                            # FIX: la barge-in istoricul și DB-ul păstrau tot răspunsul NVIDIA, nu doar ce s-a auzit.
                            raspuns_final = rostit or "[întrerupt]"
                            istoric[-1] = types.Content(role="model", parts=[types.Part(text=raspuns_final)])
                    else:
                        # NVIDIA indisponibil — cădem pe Gemini, ca plasă de siguranță.
                        print(f"[NVIDIA indisponibil pentru '{categorie}' — trec pe Gemini]")
                        _ultima_categorie_vocal = "unelte"
                        try:
                            raspuns_final = _agent_streaming_cu_fallback_chei(
                                rotatie_clienti, model, prompt_tura, istoric, lungime_inainte,
                                _la_propozitie, flag_intrerupere,
                            )
                        except Exception as e:
                            eroare_de_afisat = e

                if eroare_de_afisat is not None:
                    e = eroare_de_afisat
                    raspuns_text = f"Îmi pare rău, {UTILIZATOR}, am întâmpinat o eroare: {str(e)[:100]}"
                    print(f"[EROARE agent]: {e}")
                    # FIX: print_exc() în afara blocului except afișa doar
                    # "NoneType: None" — excepția era deja ieșită din scope.
                    traceback.print_exception(type(e), e, e.__traceback__)
                    # Mesajul utilizatorului rămâne fără răspuns: îl scoatem,
                    # ca să nu rămână "user" consecutiv în istoric.
                    # FIX: ștergem necondiționat — dacă ultimul element era un
                    # turn "model" cu function_call fără răspuns, vechea condiție
                    # (role == "user") lăsa istoricul corupt pentru totdeauna.
                    del istoric[lungime_inainte:]
                    try:
                        spune(raspuns_text)
                    except Exception as e_tts:
                        print(f"[EROARE TTS]: {type(e_tts).__name__}: {e_tts}")
            finally:
                a_raspuns_real = bool(istoric) and istoric[-1].role == "model"
                # Garantăm eliberarea flag-ului indiferent de rezultat — altfel
                # o eroare neprevăzută ar lăsa alertele de ecran blocate la
                # coadă pentru totdeauna, crezând că o conversație e încă activă.
                conversatie_activa.clear()

        # FIX: salvăm tura vocală (DB + RAG + amintiri), pe thread separat ca să nu întârziem ascultarea.
        # Salvăm doar dacă tura s-a încheiat cu un răspuns real al modelului în istoric: agent_loop_streaming
        # întoarce și mesaje de avarie (fără răspuns valid / buclă prea lungă) care NU sunt în istoric.
        if sesiune_id and raspuns_final and a_raspuns_real and eroare_de_afisat is None and raspuns_final != "[întrerupt]":
            threading.Thread(
                target=salveaza_tura,
                # fără client => doar DB + RAG: nu consumăm cotă pentru extragere de amintiri din cereri banale
                args=(sesiune_id, text_utilizator, raspuns_final,
                      None if categorie == "reflex" else next(rotatie_clienti), model),
                daemon=True,
            ).start()

        ultima_activitate = time.monotonic()  # tura s-a încheiat -> reîncepe numărătoarea inactivității

        if flag_intrerupere.is_set():
            print("[Barge-in] Revin imediat la ascultare — spune ce ai de spus.")
            # Fără pauză aici — vrem să captăm cât mai repede ce spune Vasea,
            # exact motivul pentru care a întrerupt.
            continue

        # Pauză scurtă între sfârșit redare și reluarea ascultării,
        # ca să nu captăm ecoul propriei voci (mai ales fără căști)
        time.sleep(0.3)


if __name__ == "__main__":
    # Mod standalone — conversație vocală pură, fără interfața text
    porneste_bucla_audio()
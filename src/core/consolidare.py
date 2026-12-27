"""
Consolidarea Autonomă a Memoriei (Task 4.7)

Jarvis "digeră" periodic conversațiile din DB și:
    1. DEDUPLICARE — detectează amintiri duplicate sau contradictorii și le curăță
    2. ÎMBOGĂȚIRE — combină fapte fragmentare într-un singur fapt complet
    3. AUTO-CORECȚIE — când Vasea corectează ceva, actualizează amintirile vechi greșite
    4. CREȘTEREA RELEVANȚEI — amintirile confirmate de mai multe ori capătă scor mai mare

Rulare:
    - Automat: la fiecare N conversații (configurat în main.py)
    - Manual: python -m src.core.consolidare

Arhitectură:
    consolidare() — funcția principală, apelată periodic
    _deduplicare() — curăță amintirile similare
    _imbogatire()  — combină fragmentele într-un Gemini call
    _ajusteaza_relevanta() — scade relevanța amintirilor vechi neconfirmate
"""

import re
import json
import threading
from datetime import datetime, timedelta
from google.genai import types
from src.core.database import db
from src.core.config import UTILIZATOR, personalizeaza, GEMINI_MODEL
from src.core.memory import e_suspect_de_injectie
from src.core.rag import rag

# ── Configurare ───────────────────────────────────────────────────────────────

# Similaritate minimă pentru a considera două amintiri duplicate (0-1)
PRAG_DUPLICAT = 0.92

# Câte zile fără confirmare până scădem relevanța unei amintiri
ZILE_PANA_LA_DEGRADARE = 7

# Factorul cu care scădem relevanța la fiecare ciclu de consolidare
FACTOR_DEGRADARE = 0.85

# Relevanța minimă sub care ștergem amintirea
PRAG_STERGERE = 0.1

# Cunoștințele reutilizabile de mare valoare (vezi memory.py: pornesc cu relevanță maximă „ca să nu fie
# degradate/șterse prematur") nu se degradează în timp: un fapt banal poate expira, o eroare rezolvată nu.
TIPURI_FARA_DEGRADARE = ("cod_validat", "decizie_arhitectura", "eroare_rezolvata")

# FIX: promptul de consolidare cunoștea doar 4 tipuri, deci AI-ul "turna"
# cod_validat / decizie_arhitectura / eroare_rezolvata (cele mai valoroase,
# vezi memory.py) în "fapt"/"context" sau le ștergea ca "vagi". Acum le știe
# pe toate și validăm tipul returnat.
TIPURI_VALIDE = (
    "fapt", "preferinta", "context", "corectie",
    "cod_validat", "decizie_arhitectura", "eroare_rezolvata",
)

PROMPT_CONSOLIDARE = """Analizează aceste amintiri despre utilizatorul {utilizator} și consolidează-le.

Amintiri de consolidat:
{amintiri}

Returnează DOAR un JSON valid (fără markdown):
{{
  "consolidate": [
    {{"tip": "fapt|preferinta|context|corectie|cod_validat|decizie_arhitectura|eroare_rezolvata", "continut": "amintire consolidată", "relevanta": 0.9}},
    ...
  ],
  "de_sters": [id1, id2],
  "observatii": "scurtă explicație a ce ai făcut"
}}

Reguli:
- Combină amintirile duplicate sau complementare într-una singură mai completă.
- Dacă există contradicții, păstrează cea mai recentă și marchează-o cu relevanta 1.0.
- Șterge amintirile vagi, incomplete sau redundante (pune id-ul în de_sters).
- Păstrează toate amintirile unice și valoroase.
- În "consolidate" pune DOAR amintirile NOI rezultate din combinare — NU repeta amintiri
  existente rămase neschimbate (acelea rămân automat).
- Păstrează tipul original al amintirilor (cod_validat, decizie_arhitectura și
  eroare_rezolvata sunt valoroase: nu le șterge și nu le muta în alt tip).
- Maximum 15 amintiri consolidate total.
"""
PROMPT_CONSOLIDARE = personalizeaza(PROMPT_CONSOLIDARE)

# Un singur lock pentru toate intrările (text, voce, UI): două cicluri simultane
# s-ar încurca la ștergeri.
_lock_consolidare = threading.Lock()


_NEGATII = {"nu", "n-", "nici", "niciodată", "niciodata", "fără", "fara", "nicio", "nimic", "never", "not", "no"}


def _are_negatie(text: str) -> bool:
    cuvinte = re.findall(r"[\wăâîșşțţ'-]+", (text or "").lower())
    return any(c in _NEGATII or c.startswith("n-") for c in cuvinte)


def _cifre(text: str) -> set:
    return set(re.findall(r"\d+", text or ""))


def _poate_fi_duplicat(a1: dict, a2: dict) -> bool:
    """
    Garda suplimentară după similaritatea vectorială. FIX: cu all-MiniLM, "folosește X" și
    "NU folosește X" (sau "are 18 ani" / "are 19 ani") ating ușor 0.92 cosine, deși sunt fapte
    diferite/contradictorii, iar dedup-ul ar fi șters-o pe cea corectă. Considerăm duplicate
    doar amintirile de ACELAȘI tip, cu aceeași polaritate și aceleași numere.
    """
    if a1.get("tip") != a2.get("tip"):
        return False
    if _are_negatie(a1["continut"]) != _are_negatie(a2["continut"]):
        return False
    if _cifre(a1["continut"]) != _cifre(a2["continut"]):
        return False
    return True


class ConsolidareMemorie:

    @staticmethod
    def _sterge(id_amintire: int) -> None:
        """
        FIX: ștergea doar din SQLite; vectorii rămâneau în ChromaDB și
        cauta() returna "amintiri fantomă". Acum ștergem din ambele.
        """
        db.sterge_memorie(id_amintire)
        try:
            rag.sterge_amintire(id_amintire)
        except Exception as e:
            print(f"[Consolidare] Nu am putut șterge vectorul {id_amintire}: {e}")

    def _deduplicare_rapida(self) -> int:
        """
        Detectează și șterge amintirile aproape identice din ChromaDB
        fără a apela Gemini — comparație vectorială directă.
        Returnează numărul de duplicate șterse.
        """
        amintiri = db.cauta_memorie(limita=100)
        if len(amintiri) < 2:
            return 0

        sterse = 0
        id_uri_sterse = set()

        for i, a1 in enumerate(amintiri):
            if a1["id"] in id_uri_sterse or a1.get("tip") in TIPURI_FARA_DEGRADARE:
                continue

            rezultate = rag.cauta_amintiri(a1["continut"], n=5) if hasattr(rag, "cauta_amintiri") else [
                r for r in rag.cauta(a1["continut"], n=10) if r["sursa"] == "amintiri"
            ]

            for r in rezultate:
                if r["scor"] >= PRAG_DUPLICAT and r["sursa"] == "amintiri":
                    try:
                        # Căutăm amintirea în DB după conținut
                        for a2 in amintiri:
                            if (
                                a2["id"] != a1["id"]
                                and a2["id"] not in id_uri_sterse
                                and a2.get("tip") not in TIPURI_FARA_DEGRADARE
                                and a2["continut"] == r["text"]
                                and _poate_fi_duplicat(a1, a2)
                            ):
                                # Păstrăm pe cea cu relevanță mai mare
                                de_sters = a2 if a1["relevanta"] >= a2["relevanta"] else a1
                                if de_sters["id"] not in id_uri_sterse:
                                    self._sterge(de_sters["id"])
                                    id_uri_sterse.add(de_sters["id"])
                                    sterse += 1
                    except Exception as e:
                        print(f"[Consolidare] Compararea/ștergerea unei perechi a eșuat: {e}")

                # FIX: dacă a1 a fost ștearsă (era mai puțin relevantă decât
                # duplicatul ei), NU mai comparăm vecinii ei — altfel puteam
                # șterge și un a3 "duplicat" doar cu a1, pierzând informație
                # care nu mai avea nicio copie păstrată.
                if a1["id"] in id_uri_sterse:
                    break

        return sterse

    def _ajusteaza_relevanta(self) -> int:
        """
        Scade relevanța amintirilor vechi neconfirmate.
        Șterge cele sub pragul minim.
        Returnează numărul de amintiri șterse.
        """
        amintiri = db.cauta_memorie(limita=200)
        sterse = 0
        prag_data = (datetime.now() - timedelta(days=ZILE_PANA_LA_DEGRADARE)).isoformat()

        for a in amintiri:
            if a.get("tip") in TIPURI_FARA_DEGRADARE:
                continue
            actualizat = a.get("actualizat", "")
            if actualizat < prag_data:
                noua_relevanta = a["relevanta"] * FACTOR_DEGRADARE

                if noua_relevanta < PRAG_STERGERE:
                    self._sterge(a["id"])
                    sterse += 1
                else:
                    # Actualizăm relevanța în DB
                    with db._conexiune() as con:
                        con.execute(
                            "UPDATE memorie SET relevanta=?, actualizat=? WHERE id=?",
                            (noua_relevanta, datetime.now().isoformat(), a["id"])
                        )

        return sterse

    def _consolidare_cu_ai(self, client, model: str) -> dict:
        """
        Trimite toate amintirile la Gemini pentru consolidare inteligentă.
        Returnează rezultatul consolidării.
        """
        amintiri = db.cauta_memorie(limita=50)
        if not amintiri:
            return {"consolidate": [], "de_sters": [], "observatii": "Nicio amintire de consolidat."}

        # Formatăm amintirile pentru prompt
        amintiri_text = "\n".join(
            f"[id:{a['id']}] [{a['tip']}] (relevanta:{a['relevanta']:.2f}) {a['continut']}"
            for a in amintiri
        )

        prompt = PROMPT_CONSOLIDARE.format(amintiri=amintiri_text)

        try:
            raspuns = client.models.generate_content(
                model=model,
                contents=[types.Content(
                    role="user",
                    parts=[types.Part(text=prompt)]
                )],
            )
            text = raspuns.text.strip()

            # Curățăm markdown
            if text.startswith("```"):
                text = text.split("```")[1]
                if text.startswith("json"):
                    text = text[4:]
            text = text.strip()

            date = json.loads(text)
            # FIX: modelul putea „șterge" id-uri inventate sau din afara celor 50 trimise în prompt.
            if isinstance(date, dict):
                date["_ids_prompt"] = {a["id"] for a in amintiri}
            return date

        except Exception as e:
            print(f"[Consolidare] Eroare AI: {e}")
            return {"consolidate": [], "de_sters": [], "observatii": f"Eroare: {e}"}

    def ruleaza(self, client=None, model: str = GEMINI_MODEL) -> dict | None:
        """Rulează un ciclu de consolidare; returnează None dacă unul rulează deja."""
        if not _lock_consolidare.acquire(blocking=False):
            return None
        try:
            return self._ruleaza_ciclu(client, model)
        finally:
            _lock_consolidare.release()

    def _ruleaza_ciclu(self, client, model: str) -> dict:
        """
        Rulează un ciclu complet de consolidare:
            1. Deduplicare rapidă (fără AI)
            2. Ajustare relevanță (degradare în timp)
            3. Consolidare cu AI (dacă avem client)
            4. Resincronizare RAG

        Parametri:
            client: clientul Gemini (opțional — fără el, doar pașii 1 și 2)
            model:  modelul de folosit pentru consolidare

        Returnează:
            dict cu statistici despre ce s-a făcut
        """
        print("\n[Consolidare] Ciclu de consolidare a memoriei...")
        rezultat = {
            "duplicate_sterse":   0,
            "amintiri_degradate": 0,
            "amintiri_consolidate": 0,
            "amintiri_sterse_ai": 0,
            "observatii": "",
        }

        # Pasul 1: deduplicare
        rezultat["duplicate_sterse"] = self._deduplicare_rapida()
        print(f"[Consolidare] Duplicate șterse: {rezultat['duplicate_sterse']}")

        # Pasul 2: degradare relevanță
        rezultat["amintiri_degradate"] = self._ajusteaza_relevanta()
        print(f"[Consolidare] Amintiri degradate/șterse: {rezultat['amintiri_degradate']}")

        # Pasul 3: consolidare AI (opțional)
        if client:
            date_ai = self._consolidare_cu_ai(client, model)

            if not isinstance(date_ai, dict):
                date_ai = {}

            # FIX: salvăm ÎNTÂI amintirile consolidate, apoi ștergem sursele.
            # (Înainte, o eroare la salvare după ștergere pierdea informația.)
            # FIX: AI-ul repeta adesea amintiri existente neschimbate în
            # "consolidate"; codul le salva ca rânduri NOI la fiecare ciclu
            # (la fiecare 10 mesaje) -> tabela se umfla cu duplicate. Acum
            # sărim peste orice text deja existent, și dacă acel text apare
            # la un id din "de_sters", scoatem acel id din "de_sters" ca să nu
            # pierdem amintirea.
            toate_existente = db.cauta_memorie(limita=1_000_000)
            existente_txt = {
                a["continut"].strip().lower() for a in toate_existente
            }
            id_dupa_text: dict[str, set[int]] = {}
            tip_dupa_id: dict[int, str] = {}
            for a_ex in toate_existente:
                cheie = a_ex["continut"].strip().lower()
                id_dupa_text.setdefault(cheie, set()).add(a_ex["id"])
                tip_dupa_id[a_ex["id"]] = a_ex.get("tip", "")

            de_sters_brut = date_ai.get("de_sters") or []
            if not isinstance(de_sters_brut, list):
                de_sters_brut = []
            ids_protejate_consolidate: set[int] = set()

            for a in date_ai.get("consolidate") or []:
                if not isinstance(a, dict):
                    continue
                continut = str(a.get("continut", "")).strip()
                tip = a.get("tip", "fapt")
                if tip not in TIPURI_VALIDE:
                    tip = "fapt"
                try:
                    relevanta = max(0.0, min(1.0, float(a.get("relevanta", 0.9))))
                except (TypeError, ValueError):
                    relevanta = 0.9

                if continut and len(continut) > 10 and not e_suspect_de_injectie(continut):
                    cheie = continut.lower()
                    if cheie not in existente_txt:
                        db.salveaza_memorie(
                            tip=tip,
                            continut=continut,
                            sursa="consolidare_autonoma",
                            relevanta=relevanta,
                        )
                        existente_txt.add(cheie)
                        rezultat["amintiri_consolidate"] += 1
                    elif cheie in id_dupa_text:
                        ids_protejate_consolidate.update(id_dupa_text[cheie])

            # Ștergem amintirile marcate de AI (respectând TIPURI_FARA_DEGRADARE
            # și protejând id-urile al căror text a fost păstrat în "consolidate")
            ids_permise = date_ai.get("_ids_prompt")
            for id_sters in de_sters_brut:
                try:
                    id_int = int(id_sters)
                    if ids_permise is not None and id_int not in ids_permise:
                        continue
                    if id_int in ids_protejate_consolidate:
                        continue
                    if tip_dupa_id.get(id_int) in TIPURI_FARA_DEGRADARE:
                        continue
                    self._sterge(id_int)
                    rezultat["amintiri_sterse_ai"] += 1
                except Exception as e:
                    print(f"[Consolidare] Ștergerea amintirii {id_sters!r} a eșuat: {e}")

            rezultat["observatii"] = str(date_ai.get("observatii", ""))
            print(f"[Consolidare] AI: {rezultat['amintiri_consolidate']} consolidate, "
                  f"{rezultat['amintiri_sterse_ai']} șterse.")
            if rezultat["observatii"]:
                print(f"[Consolidare] Observații: {rezultat['observatii']}")

        # Pasul 4: resincronizăm RAG cu starea nouă a DB
        rag.sincronizeaza_din_db()
        print(f"[Consolidare] RAG resincronizat. Statistici: {rag.statistici()}")

        return rezultat


# ── Instanță globală ──────────────────────────────────────────────────────────

consolidare = ConsolidareMemorie()


if __name__ == "__main__":
    print("\n=== Test Consolidare Autonomă ===\n")

    # Adăugăm câteva amintiri duplicate pentru test
    db.salveaza_memorie("fapt", "Vasea are 18 ani", "test", 0.9)
    db.salveaza_memorie("fapt", "Vasea este în vârstă de 18 ani", "test", 0.8)
    db.salveaza_memorie("preferinta", "Vasea preferă răspunsuri scurte", "test", 0.7)
    db.salveaza_memorie("preferinta", "Vasea vrea răspunsuri concise și la obiect", "test", 0.9)

    print(f"Amintiri înainte: {db.statistici()['amintiri']}")

    # Rulăm consolidarea fără AI (doar deduplicare + degradare)
    rezultat = consolidare.ruleaza(client=None)

    print(f"\nAmintiri după: {db.statistici()['amintiri']}")
    print(f"Rezultat: {rezultat}")
    print("\n✅ Consolidare funcționează.")
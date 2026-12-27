"""
Vederea Ecranului (Task 6.1)

Jarvis poate acum să "vadă" ecranul: face un screenshot și îl trimite la
Gemini (multimodal) pentru analiză vizuală. Două unelte:

1. vezi_ecranul(intrebare)   -> descriere generală / răspuns la o întrebare
                                despre ce se vede pe ecran
2. gaseste_pe_ecran(element) -> localizează un element specific (buton,
                                câmp, iconiță) și returnează coordonatele
                                lui exacte în pixeli, gata de folosit cu
                                uneltele din control_ecran.py

Cum funcționează localizarea:
    Gemini poate returna bounding box-uri normalizate (scală 0-1000, format
    [y_min, x_min, y_max, x_max]) pentru obiecte dintr-o imagine. Convertim
    coordonatele normalizate în pixeli reali, folosind rezoluția ecranului
    curent (dimensiunea screenshot-ului efectiv, nu una presupusă).

Dependențe:
    pip install pyautogui pillow --break-system-packages

    Pe Arch/X11, dacă pyautogui.screenshot() dă eroare, instalează scrot
    ca fallback (Pillow >= 10 are suport nativ, dar unele setup-uri tot
    au nevoie de el):
        sudo pacman -S scrot

IMPORTANT: acest modul funcționează doar pe X11. Pe Wayland, capturarea
ecranului prin pyautogui nu funcționează din motive de securitate ale
protocolului — ar trebui înlocuit cu grim/slurp sau alt tool nativ Wayland.
"""

import os
import json
import itertools
from io import BytesIO

try:
    import pyautogui
except Exception as _e_pyautogui:  # FIX: KeyError('DISPLAY') pe Wayland/headless, nu doar ImportError
    pyautogui = None
    _EROARE_PYAUTOGUI = f"{type(_e_pyautogui).__name__}: {_e_pyautogui}"
else:
    _EROARE_PYAUTOGUI = ""
from dotenv import load_dotenv
from google import genai
from google.genai import types
from src.core.registry import unealta
from src.core.config import UTILIZATOR, personalizeaza, GEMINI_MODEL

load_dotenv()


# ---- Client Gemini propriu pentru acest modul ----
# Uneltele nu primesc clientul din agent_loop (Gemini le apelează direct,
# fără parametri Python în plus), deci construim propria rotație de chei,
# identic cu logica din main.py / audio_loop.py.
_gemini_chei = [
    os.getenv(f"GEMINI_API_KEY{'' if i == 0 else f'_{i+1}'}")
    for i in range(5)
]
_gemini_chei = [k for k in _gemini_chei if k]
_clienti_vedere = [genai.Client(api_key=k) for k in _gemini_chei] if _gemini_chei else []
_rotatie_vedere = itertools.cycle(_clienti_vedere) if _clienti_vedere else None

# Coduri HTTP care înseamnă "încearcă următoarea cheie", nu "eroare fatală"
_ERORI_FALLBACK = (403, 429, 500, 503)

try:
    import httpx
    _EXCEPTII_RETEA = (httpx.RemoteProtocolError, httpx.ConnectError, httpx.ReadError, httpx.TimeoutException)
except ImportError:
    _EXCEPTII_RETEA = ()


def _eroare_temporara(e: Exception) -> bool:
    # FIX: varianta veche căuta \"500\" ca substring (ex. \"max_tokens=5000\") și nu
    # recunoștea 502/504 sau ReadError. Aceeași logică ca în main.py.
    import re as _re
    if _EXCEPTII_RETEA and isinstance(e, _EXCEPTII_RETEA):
        return True
    for atribut in ("code", "status_code"):
        cod = getattr(e, atribut, None)
        if isinstance(cod, int) and cod in _ERORI_FALLBACK + (502, 504):
            return True
    mesaj = str(e)
    if any(_re.search(rf"(?<!\d){c}(?!\d)", mesaj) for c in _ERORI_FALLBACK + (502, 504)):
        return True
    return any(m in mesaj.upper() for m in ("UNAVAILABLE", "RESOURCE_EXHAUSTED", "OVERLOADED", "DEADLINE_EXCEEDED"))


def _genereaza_cu_fallback(**kwargs):
    """
    Apelează generate_content încercând pe rând TOATE cheile Gemini
    disponibile, nu doar cea care iese din rotație în momentul curent.

    Fără asta, dacă cheia care iese la rând e invalidă/blocată (403 etc.),
    unealta de vedere eșuează direct — chiar dacă alte chei ar fi mers.
    """
    if _rotatie_vedere is None:
        raise RuntimeError(
            "Nicio GEMINI_API_KEY disponibilă pentru modulul de vedere (src/tools/vedere.py)."
        )

    ultima_eroare = None
    for _ in range(len(_clienti_vedere)):
        client = next(_rotatie_vedere)
        try:
            return client.models.generate_content(**kwargs)
        except Exception as e:
            ultima_eroare = e
            if _eroare_temporara(e):
                continue
            raise

    raise RuntimeError(f"Toate cheile Gemini au eșuat pentru modulul de vedere: {ultima_eroare}")


def _screenshot_bytes() -> tuple[bytes, int, int]:
    """Face un screenshot și returnează (bytes PNG, lățime, înălțime)."""
    if pyautogui is None:
        raise RuntimeError(
            f"Captura de ecran nu e disponibilă (pyautogui nu a putut porni: {_EROARE_PYAUTOGUI}). "
            "Necesită X11 cu DISPLAY setat."
        )
    imagine = pyautogui.screenshot()
    latime, inaltime = imagine.size
    buffer = BytesIO()
    imagine.save(buffer, format="PNG")
    return buffer.getvalue(), latime, inaltime


# ==============================================================
# VEDERE GENERALĂ
# ==============================================================

@unealta(
    description=(
        "Face un screenshot al ecranului curent și îl analizează vizual cu "
        "AI, returnând o descriere a ceea ce se vede (ferestre deschise, "
        "conținut, text vizibil, stare generală a ecranului). Folosește "
        "pentru 'ce am pe ecran?', 'ce fac acum?', 'descrie ecranul', "
        "'citește ce scrie acolo' etc."
    ),
    parameters={
        "intrebare": {
            "type": "STRING",
            "description": (
                "Ce anume să observe/răspundă despre ecran. "
                "Default: o descriere generală a ecranului."
            ),
            "optional": True,
        }
    },
)
def vezi_ecranul(intrebare: str = "Descrie pe scurt ce se vede pe ecran."):
    """Screenshot + analiză vizuală — NVIDIA multimodal (cascadă 3 modele) întâi, Gemini ca plasă de siguranță."""
    try:
        img_bytes, _, _ = _screenshot_bytes()
    except Exception as e:
        return f"Nu am putut face screenshot: {str(e)}"

    from src.core.llm_provider import intreaba_nvidia_multimodal
    rezultat = intreaba_nvidia_multimodal(img_bytes, intrebare)
    if rezultat:
        return rezultat

    print("[Vedere] NVIDIA multimodal indisponibil — încerc Gemini...")
    try:
        raspuns = _genereaza_cu_fallback(
            model=GEMINI_MODEL,
            contents=[
                types.Content(
                    role="user",
                    parts=[
                        types.Part.from_bytes(data=img_bytes, mime_type="image/png"),
                        types.Part(text=intrebare),
                    ],
                )
            ],
        )
        return (raspuns.text or "Nu am obținut niciun răspuns de la analiza vizuală.").strip()
    except Exception as e:
        return f"Eroare la analiza ecranului (NVIDIA și Gemini indisponibile): {str(e)}"


# ==============================================================
# LOCALIZARE ELEMENTE (pentru control ulterior)
# ==============================================================

_PROMPT_LOCALIZARE = """Analizează imaginea (un screenshot al ecranului) și găsește elementul descris mai jos.

Element căutat: {element}

Returnează DOAR un JSON valid (fără markdown, fără text explicativ), cu formatul exact:
{{"gasit": true, "box_2d": [y_min, x_min, y_max, x_max], "eticheta": "ce ai găsit"}}

box_2d este normalizat pe o scală 0-1000 (NU pixeli reali), format [y_min, x_min, y_max, x_max].
Dacă nu găsești elementul, returnează exact:
{{"gasit": false, "box_2d": null, "eticheta": ""}}
"""


@unealta(
    description=(
        "Localizează un element specific pe ecran (buton, câmp de text, "
        "iconiță, link, fereastră etc.) și returnează coordonatele lui "
        "exacte în pixeli. Folosește ÎNTOTDEAUNA această unealtă ÎNAINTE "
        "de orice click, mișcare de mouse sau interacțiune — nu ghici "
        "niciodată coordonate direct."
    ),
    parameters={
        "element": {
            "type": "STRING",
            "description": (
                "Descrierea elementului de găsit, cât mai specifică. "
                "Ex: 'butonul Trimite din formular', "
                "'câmpul de căutare din bara browserului', "
                "'iconița X din colțul din dreapta sus'."
            ),
        }
    },
)
def gaseste_pe_ecran(element: str):
    """Găsește un element pe ecran și returnează coordonatele lui centrale în pixeli."""
    try:
        img_bytes, latime, inaltime = _screenshot_bytes()
    except Exception as e:
        return f"Nu am putut face screenshot: {str(e)}"

    try:
        raspuns = _genereaza_cu_fallback(
            model=GEMINI_MODEL,
            contents=[
                types.Content(
                    role="user",
                    parts=[
                        types.Part.from_bytes(data=img_bytes, mime_type="image/png"),
                        types.Part(text=_PROMPT_LOCALIZARE.format(element=element)),
                    ],
                )
            ],
            config=types.GenerateContentConfig(response_mime_type="application/json"),
        )
        text = (raspuns.text or "").strip()
        if text.startswith("```"):
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]
        date = json.loads(text.strip())
    except Exception as e:
        return f"Eroare la localizare: {str(e)}"

    if not date.get("gasit") or not date.get("box_2d"):
        return f"Nu am găsit '{element}' pe ecran."

    y_min, x_min, y_max, x_max = date["box_2d"]

    # Conversie din scala normalizată 0-1000 în pixeli reali,
    # folosind rezoluția EFECTIVĂ a screenshot-ului (nu una presupusă).
    px_x_min = round(x_min / 1000 * latime)
    px_x_max = round(x_max / 1000 * latime)
    px_y_min = round(y_min / 1000 * inaltime)
    px_y_max = round(y_max / 1000 * inaltime)

    centru_x = (px_x_min + px_x_max) // 2
    centru_y = (px_y_min + px_y_max) // 2

    eticheta = date.get("eticheta", element)
    return f"Găsit: '{eticheta}' — centru la ({centru_x}, {centru_y}), colț stânga-sus ({px_x_min}, {px_y_min}), colț dreapta-jos ({px_x_max}, {px_y_max})."


# ==============================================================
# ANALIZĂ PENTRU ALERTĂ PROACTIVĂ (folosită de monitor_ecran.py)
# ==============================================================
# NU e @unealta — Gemini nu o alege din conversație. E chemată direct de
# monitor_ecran.py (Task 6.5), în fundal, când detectează o schimbare
# vizuală locală (fără cost API) și vrea să decidă dacă merită să te
# deranjeze cu o notificare.

_PROMPT_ALERTA = """Analizează acest screenshot al ecranului utilizatorului (numit {utilizator}).
Ești Jarvis — asistentul lui AI, cu personalitate calmă, profesionistă, cu
un strop de umor sec britanic (gen Jarvis din Iron Man).

Clasifică ce vezi în UNA din trei categorii:

1. "urgent" — ceva ce necesită atenția lui IMEDIATĂ:
   - mesaj de eroare sau crash
   - dialog/pop-up de sistem sau al unei aplicații care așteaptă un răspuns
   - mesaj important vizibil într-o aplicație de chat/email
   - orice altceva neobișnuit care pare să necesite intervenție

2. "comentariu" — NU e urgent, dar merită o remarcă scurtă, witty, în
   personajul tău (Jarvis) — ex: un test care tocmai a trecut, un commit
   reușit, ceva amuzant sau notabil vizibil pe ecran, un moment de progres
   clar în muncă. Folosește asta RAR și doar când chiar ai ceva de spus,
   nu pentru orice fereastră deschisă.

3. "nimic" — activitate normală de rutină (scris cod, navigare, citit),
   fără nimic notabil în niciuna din categoriile de mai sus.

Ignoră ÎNTOTDEAUNA:
- promptul de confirmare "[da/nu]" din terminalul Jarvis însuși (linia
  care începe cu "⚠️ Jarvis dorește să execute..."), sau orice text produs
  chiar de Jarvis în conversația cu utilizatorul — {utilizator} e deja implicat
  activ în acea conversație, nu are nevoie de o alertă separată

Returnează DOAR un JSON valid (fără markdown):
{"tip": "urgent"|"comentariu"|"nimic", "mesaj": "text scurt, o propoziție, doar dacă tip != nimic"}
"""
_PROMPT_ALERTA = personalizeaza(_PROMPT_ALERTA)


def _parseaza_json_alerta(text: str) -> dict | None:
    """Extrage {"tip", "mesaj"} dintr-un răspuns text, tolerant la ```json fences."""
    text = (text or "").strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
    try:
        date = json.loads(text.strip())
    except (json.JSONDecodeError, IndexError):
        return None
    if not isinstance(date, dict):
        return None

    tip = str(date.get("tip", "nimic")).strip().lower()
    if tip not in ("urgent", "comentariu", "nimic"):
        tip = "nimic"
    return {"tip": tip, "mesaj": str(date.get("mesaj", "")).strip()}


def analizeaza_ecran_complet() -> dict:
    """
    Analizează ecranul curent și clasifică ce vede în "urgent" (alertă,
    ca înainte), "comentariu" (remarcă de personalitate, non-urgentă) sau
    "nimic". NVIDIA multimodal (cascadă 3 modele) ÎNTÂI — rulează la
    fiecare 3 secunde din monitor_ecran.py, deci e cel mai mare consumator
    de cerere; Gemini rămâne doar plasă de siguranță dacă NVIDIA eșuează
    complet.

    Returnează:
        {"tip": "urgent"|"comentariu"|"nimic", "mesaj": "..."}

    Eșecurile sunt tratate silențios ({"tip": "nimic", "mesaj": ""}) — o
    analiză ratată ocazional e mult mai puțin gravă decât un crash al
    thread-ului de monitorizare din monitor_ecran.py.
    """
    gol = {"tip": "nimic", "mesaj": ""}

    try:
        img_bytes, _, _ = _screenshot_bytes()
    except Exception as e:
        print(f"[Vedere] Eroare screenshot pentru analiză: {e}")
        return gol

    from src.core.llm_provider import intreaba_nvidia_multimodal
    text_nvidia = intreaba_nvidia_multimodal(img_bytes, _PROMPT_ALERTA)
    if text_nvidia:
        rezultat = _parseaza_json_alerta(text_nvidia)
        if rezultat is not None:
            return rezultat
        print("[Vedere] NVIDIA a răspuns, dar JSON-ul nu a putut fi parsat — încerc Gemini...")
    else:
        print("[Vedere] NVIDIA multimodal indisponibil pentru monitorizare — încerc Gemini...")

    try:
        raspuns = _genereaza_cu_fallback(
            model=GEMINI_MODEL,
            contents=[
                types.Content(
                    role="user",
                    parts=[
                        types.Part.from_bytes(data=img_bytes, mime_type="image/png"),
                        types.Part(text=_PROMPT_ALERTA),
                    ],
                )
            ],
            config=types.GenerateContentConfig(response_mime_type="application/json"),
        )
        rezultat = _parseaza_json_alerta(raspuns.text or "")
        return rezultat if rezultat is not None else gol
    except Exception as e:
        print(f"[Vedere] Eroare la analiza ecranului: {e}")
        return gol


def analizeaza_pentru_alerta() -> tuple[bool, str]:
    """
    Păstrată pentru compatibilitate — echivalent cu analizeaza_ecran_complet(),
    dar returnează doar (relevant, mesaj) pentru categoria "urgent"
    (comportamentul vechi, dinaintea categoriei "comentariu").
    """
    rezultat = analizeaza_ecran_complet()
    if rezultat["tip"] == "urgent":
        return True, rezultat["mesaj"]
    return False, ""
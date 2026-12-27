"""
Integrarea API-urilor Externe (Task 2.7)

Două servicii, ambele gratuite, fără cheie API:
1. Meteo — Open-Meteo (geocoding + forecast, fără cont, fără limite practice)
2. Căutare web — Google Search prin Gemini (grounding), cu DuckDuckGo ca rezervă

Grounding-ul cu Google Search poate să nu fie disponibil pe cheile din planul
gratuit (sau se taxează peste cota lunară); în acest caz rămâne DuckDuckGo.

IMPORTANT despre DuckDuckGo: NU e o căutare web completă cu linkuri clasate
ca Google. Returnează doar "instant answers" — definiții, fapte rapide,
subiecte cunoscute (oameni celebri, locuri, concepte). Pentru întrebări
foarte specifice sau recente, poate returna gol. Descrierea uneltei
reflectă explicit limitarea asta, ca Gemini să nu se aștepte la prea mult.

Calendarul Google (parte separată din Task 2.7) e într-un fișier diferit
(calendar_google.py), pentru că necesită OAuth și e mai complex.
"""

import os
import threading
import requests
from src.core.registry import unealta
from src.core.config import valoare, GEMINI_MODEL


# ==============================================================
# METEO — Open-Meteo
# ==============================================================

_GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

# Coduri meteo Open-Meteo -> descriere în română
# (Open-Meteo folosește codurile standard WMO)
_COD_VREME = {
    0: "cer senin",
    1: "în general senin", 2: "parțial înnorat", 3: "înnorat",
    45: "ceață", 48: "ceață cu chiciură",
    51: "burniță ușoară", 53: "burniță moderată", 55: "burniță densă",
    56: "burniță înghețată ușoară", 57: "burniță înghețată densă",
    66: "ploaie înghețată ușoară", 67: "ploaie înghețată puternică",
    77: "fulgi de zăpadă", 85: "averse de ninsoare ușoare", 86: "averse de ninsoare puternice",
    61: "ploaie ușoară", 63: "ploaie moderată", 65: "ploaie puternică",
    71: "ninsoare ușoară", 73: "ninsoare moderată", 75: "ninsoare puternică",
    80: "averse ușoare", 81: "averse moderate", 82: "averse violente",
    95: "furtună", 96: "furtună cu grindină", 99: "furtună puternică cu grindină",
}


def _descrie_vreme(cod: int) -> str:
    return _COD_VREME.get(cod, f"cod meteo necunoscut ({cod})")


@unealta(
    description=(
        "Returnează vremea curentă și prognoza pentru un oraș sau localitate. "
        "Folosește pentru 'ce vreme e în X?', 'cum e afară?', 'plouă mâine?' etc. "
        "Dacă utilizatorul nu specifică un oraș, lasă parametrul gol (se folosește orașul implicit configurat)."
    ),
    parameters={
        "oras": {
            "type": "STRING",
            "description": "Numele orașului sau localității. Ex: 'Chișinău', 'București', 'Iași'. Gol = orașul implicit.",
            "optional": True,
        }
    },
)
def vremea(oras: str = ""):
    """Vremea curentă pentru un oraș, via Open-Meteo (geocoding + forecast)."""
    # FIX: orașul implicit era hardcodat „Chișinău". Acum se citește din .env (JARVIS_ORAS).
    oras = (oras or "").strip() or valoare("locatie", "oras", "Chișinău", env="JARVIS_ORAS")
    try:
        # Pasul 1: geocoding — transformăm numele orașului în coordonate
        geo_raspuns = requests.get(
            _GEOCODING_URL,
            params={"name": oras, "count": 1, "language": "ro"},
            timeout=10,
        )
        geo_raspuns.raise_for_status()
        geo_date = geo_raspuns.json()

        rezultate = geo_date.get("results")
        if not rezultate:
            return f"Nu am găsit localitatea '{oras}'. Verifică numele și încearcă din nou."

        loc = rezultate[0]
        lat, lon = loc["latitude"], loc["longitude"]
        nume_gasit = loc.get("name", oras)
        tara = loc.get("country", "")

        # Pasul 2: forecast — cerem vremea curentă pe coordonatele găsite
        meteo_raspuns = requests.get(
            _FORECAST_URL,
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,relative_humidity_2m,weather_code,wind_speed_10m",
                "daily": "temperature_2m_max,temperature_2m_min,weather_code",
                "timezone": "auto",
                "forecast_days": 2,  # azi + mâine
            },
            timeout=10,
        )
        meteo_raspuns.raise_for_status()
        meteo_date = meteo_raspuns.json()

        curent = meteo_date["current"]
        zilnic = meteo_date["daily"]

        temp_curenta = curent["temperature_2m"]
        umiditate = curent["relative_humidity_2m"]
        vant = curent["wind_speed_10m"]
        vreme_curenta = _descrie_vreme(curent["weather_code"])

        temp_max_azi = zilnic["temperature_2m_max"][0]
        temp_min_azi = zilnic["temperature_2m_min"][0]
        temp_max_maine = zilnic["temperature_2m_max"][1]
        temp_min_maine = zilnic["temperature_2m_min"][1]
        vreme_maine = _descrie_vreme(zilnic["weather_code"][1])

        return (
            f"Vreme în {nume_gasit}, {tara}: {temp_curenta}°C, {vreme_curenta}, "
            f"umiditate {umiditate}%, vânt {vant} km/h. "
            f"Azi: {temp_min_azi}°C–{temp_max_azi}°C. "
            f"Mâine: {temp_min_maine}°C–{temp_max_maine}°C, {vreme_maine}."
        )

    except requests.exceptions.Timeout:
        return "Serviciul de meteo nu a răspuns la timp. Încearcă din nou."
    except requests.exceptions.RequestException as e:
        return f"Eroare la accesarea serviciului de meteo: {str(e)}"
    except (KeyError, IndexError) as e:
        return f"Răspuns neașteptat de la serviciul de meteo: {str(e)}"


# ==============================================================
# CĂUTARE WEB — Google Search (Gemini) + DuckDuckGo ca rezervă
# ==============================================================

_DDG_URL = "https://api.duckduckgo.com/"


_lock_chei_cautare = threading.Lock()
_idx_cheie_cautare = 0


def _cauta_google(interogare: str) -> str | None:
    """
    Răspuns bazat pe Google Search, cerut într-un apel Gemini separat.
    Rotește cheia de start între apeluri și încearcă pe rând toate cheile;
    None dacă nu s-a obținut un răspuns cu surse.
    """
    global _idx_cheie_cautare
    chei = [k for k in (os.getenv(f"GEMINI_API_KEY{'' if i == 0 else f'_{i+1}'}") for i in range(5)) if k]
    if not chei:
        return None
    with _lock_chei_cautare:
        start = _idx_cheie_cautare % len(chei)
        _idx_cheie_cautare = (start + 1) % len(chei)
    chei_rotate = chei[start:] + chei[:start]
    for cheie in chei_rotate:
        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=cheie, http_options=types.HttpOptions(timeout=20_000))
            raspuns = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=interogare,
                config=types.GenerateContentConfig(
                    tools=[types.Tool(google_search=types.GoogleSearch())],
                ),
            )
            text = (raspuns.text or "").strip()
            meta = raspuns.candidates[0].grounding_metadata
            surse = [c.web.title for c in (meta and meta.grounding_chunks) or [] if c.web and c.web.title]
        except Exception as e:
            print(f"[Căutare] Google Search eșuat ({str(e)[:80]})")
            continue
        # fără surse = modelul n-a căutat, deci nu-l tratăm drept rezultat de pe web
        if not text or not surse:
            return None
        return f"{text}\nSurse: {', '.join(list(dict.fromkeys(surse))[:5])}"
    return None


@unealta(
    description=(
        "Caută pe internet (Google Search) fapte, definiții, știri sau informații "
        "recente și întoarce un răspuns cu sursele. Dacă Google Search nu e disponibil, "
        "cade pe DuckDuckGo, care acoperă doar subiecte bine documentate. Dacă nu "
        "găsești nimic, spune-i utilizatorului, nu inventa un răspuns. "
        "Folosește pentru 'ce este X?', 'cine a fost X?', 'caută X' etc."
    ),
    parameters={
        "interogare": {
            "type": "STRING",
            "description": "Termenul sau întrebarea de căutat.",
        }
    },
    max_linii=30,
)
def cauta_web(interogare: str):
    """Caută pe Google (prin Gemini), apoi pe DuckDuckGo dacă nu reușește."""
    rezultat = _cauta_google(interogare)
    if rezultat:
        return rezultat
    try:
        raspuns = requests.get(
            _DDG_URL,
            params={
                "q": interogare,
                "format": "json",
                "no_html": 1,
                "skip_disambig": 1,
            },
            timeout=10,
        )
        raspuns.raise_for_status()
        date = raspuns.json()

        # Verificăm sursele de răspuns în ordine de prioritate
        if date.get("AbstractText"):
            sursa = date.get("AbstractSource", "sursă necunoscută")
            url = date.get("AbstractURL", "")
            return f"{date['AbstractText']} (sursă: {sursa}, {url})"

        if date.get("Answer"):
            return date["Answer"]

        if date.get("Definition"):
            sursa = date.get("DefinitionSource", "")
            return f"{date['Definition']} (sursă: {sursa})"

        # Fallback: subiecte înrudite, dacă există
        subiecte_inrudite = date.get("RelatedTopics", [])
        rezultate_text = []
        for subiect in subiecte_inrudite[:5]:
            if "Text" in subiect:
                rezultate_text.append(subiect["Text"])

        if rezultate_text:
            return "Nu am găsit un răspuns direct, dar subiecte înrudite: " + " | ".join(rezultate_text)

        return (
            f"Nu am găsit niciun rezultat pentru '{interogare}'. "
            f"DuckDuckGo Instant Answer nu acoperă căutări web complete — "
            f"pentru rezultate detaliate, o căutare manuală în browser ar fi mai potrivită."
        )

    except requests.exceptions.Timeout:
        return "Serviciul de căutare nu a răspuns la timp. Încearcă din nou."
    except requests.exceptions.RequestException as e:
        return f"Eroare la accesarea serviciului de căutare: {str(e)}"
"""
Profilul Utilizatorului și Preferințele (Task 4.2)

Strat de abstractizare peste tabelul `profil` din JarvisDB.
Definește cheile standard ale profilului, valorile implicite și
o funcție care construiește un bloc de context injectabil în system prompt.

Cheile de profil sunt constante tipizate — nu string-uri magice împrăștiate
prin cod. Dacă adaugi o cheie nouă, o adaugi aici și e disponibilă peste tot.

Utilizare:
    from src.core.profile import profil
    profil.seteaza("editor", "code")
    print(profil.get("editor"))
    print(profil.bloc_context())   # injectat în system prompt
"""

import platform
import shutil
from pathlib import Path

from src.core.database import db
from src.core.config import UTILIZATOR, valoare

_RADACINA = Path(__file__).resolve().parents[2]


# ── Cheile standard ale profilului ───────────────────────────────────────────
# Modifică valorile implicite ca să corespundă cu sistemul tău.

CHEI_PROFIL = {
    # Date personale
    "nume":                 UTILIZATOR,
    "limba":                "română",

    # Sistem
    "os":                   "Arch Linux",
    "terminal":             "alacritty",
    "editor":               "code",
    "browser":              "vivaldi",
    "file_manager":         "nautilus",
    "audio_server":         "PipeWire",

    # Proiect curent
    "director_proiect":     str(_RADACINA),
    "repo_git":             "jarvis-assistant",
    "limbaj_principal":     "Python",
    "venv_path":            str(_RADACINA / "venv"),

    # Preferințe Jarvis
    "stil_raspuns":         "concis",        # concis / detaliat
    "mod_implicit":         "text",          # text / voce
    "confirmare_comenzi":   "da",            # da / nu
}


def _os_detectat(implicit: str) -> str:
    """Numele distribuției din /etc/os-release (Linux), altfel sistemul de operare detectat."""
    try:
        for linie in Path("/etc/os-release").read_text(encoding="utf-8").splitlines():
            if linie.startswith("PRETTY_NAME="):
                return linie.split("=", 1)[1].strip().strip('"') or implicit
    except OSError:
        pass
    return platform.system() or implicit


def _aplicatie_detectata(alias: str, implicit: str) -> str:
    """Aplicația configurată ([aplicatii] / JARVIS_APP_*) sau prima instalată dintr-o listă comună."""
    configurat = valoare("aplicatii", alias, "", env=f"JARVIS_APP_{alias.upper()}")
    if configurat:
        return configurat
    candidati = {
        "browser": ["vivaldi", "firefox", "chromium", "google-chrome-stable", "brave", "opera"],
        "editor": ["code", "codium", "code-oss", "zed", "kate", "gedit"],
        "terminal": ["alacritty", "kitty", "konsole", "gnome-terminal", "xfce4-terminal", "foot",
                     "wezterm", "xterm"],
        "file_manager": ["nautilus", "dolphin", "thunar", "pcmanfm", "nemo"],
    }[alias]
    return next((c for c in candidati if shutil.which(c)), implicit)


def _valori_implicite() -> dict:
    """
    FIX: valorile de sistem erau hardcodate pentru mașina autorului (Arch/vivaldi/alacritty/
    nautilus) și ajungeau în system prompt chiar dacă pe sistemul real erau altele sau lipseau.
    Acum sunt detectate (cu aceleași valori vechi ca rezervă).
    """
    val = dict(CHEI_PROFIL)
    val["os"] = _os_detectat(val["os"])
    for alias in ("terminal", "editor", "browser", "file_manager"):
        val[alias] = _aplicatie_detectata(alias, val[alias])
    val["audio_server"] = "PipeWire" if shutil.which("pipewire") else (
        "PulseAudio" if shutil.which("pulseaudio") or shutil.which("pactl") else val["audio_server"])
    return val


class ProfilUtilizator:
    """
    Interfața pentru profilul utilizatorului.
    La inițializare, populează cheile lipsă cu valorile implicite din CHEI_PROFIL.
    """

    def __init__(self):
        self._initializeaza_valori_implicite()

    def _initializeaza_valori_implicite(self):
        """
        Pune valorile implicite din CHEI_PROFIL pentru orice cheie
        care nu există încă în DB. Nu suprascrie valorile existente.
        """
        for cheie, valoare_implicita in _valori_implicite().items():
            existent = db.get_profil(cheie)
            if not existent:
                db.seteaza_profil(cheie, valoare_implicita)
            elif cheie in ("director_proiect", "venv_path") and not Path(existent).exists():
                # FIX: căile derivate din locația repo-ului se salvau o singură dată; după mutarea/
                # clonarea proiectului în alt loc (DB-ul din ~/.jarvis e partajat) rămâneau greșite.
                db.seteaza_profil(cheie, valoare_implicita)

    def get(self, cheie: str, default: str = "") -> str:
        """Returnează valoarea unei chei din profil."""
        return db.get_profil(cheie, default)

    def seteaza(self, cheie: str, valoare: str):
        """Setează sau actualizează o valoare în profil."""
        db.seteaza_profil(cheie, valoare)
        print(f"[Profil] {cheie} = {valoare}")

    def tot(self) -> dict:
        """Returnează întreg profilul."""
        return db.get_tot_profilul()

    def bloc_context(self) -> str:
        """
        Construiește un bloc de text cu informațiile din profil,
        gata de injectat în system prompt-ul lui Jarvis.

        Exemplu output:
            === Profil utilizator ===
            Nume: Vasea | OS: Arch Linux | Editor: VS Code
            Director proiect: /home/utilizator/...
            Preferințe: răspunsuri concise, mod text
        """
        p = self.tot()

        bloc = "=== Profil utilizator ===\n"
        bloc += f"Nume: {p.get('nume', UTILIZATOR)} | "
        bloc += f"OS: {p.get('os', 'Linux')} | "
        bloc += f"Terminal: {p.get('terminal', 'N/A')} | "
        bloc += f"Editor: {p.get('editor', 'N/A')} | "
        bloc += f"Browser: {p.get('browser', 'N/A')}\n"
        bloc += f"Director proiect: {p.get('director_proiect', 'N/A')}\n"
        bloc += f"Limbaj principal: {p.get('limbaj_principal', 'Python')} | "
        bloc += f"Venv: {p.get('venv_path', 'N/A')}\n"
        bloc += f"Stil răspuns: {p.get('stil_raspuns', 'concis')} | "
        bloc += f"Mod implicit: {p.get('mod_implicit', 'text')} | "
        bloc += f"Confirmare comenzi: {p.get('confirmare_comenzi', 'da')}\n"

        # Adaugă orice cheie extra care nu face parte din setul standard
        chei_standard = set(CHEI_PROFIL.keys())
        chei_extra = {k: v for k, v in p.items() if k not in chei_standard}
        if chei_extra:
            bloc += "Extra: " + ", ".join(f"{k}={v}" for k, v in chei_extra.items()) + "\n"

        return bloc.strip()


# ── Instanță globală ──────────────────────────────────────────────────────────

profil = ProfilUtilizator()


if __name__ == "__main__":
    print("\n=== Test ProfilUtilizator ===\n")
    print("Profil complet:")
    for cheie, val in profil.tot().items():
        print(f"  {cheie}: {val}")

    print("\nBloc context pentru system prompt:")
    print(profil.bloc_context())

    # Test modificare
    profil.seteaza("stil_raspuns", "detaliat")
    print(f"\nStil răspuns actualizat: {profil.get('stil_raspuns')}")
    profil.seteaza("stil_raspuns", "concis")  # resetăm
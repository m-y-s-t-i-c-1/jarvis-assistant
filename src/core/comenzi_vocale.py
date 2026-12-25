"""
Comenzi vocale care nu depind de hardware audio (testabile fără torch/sounddevice).
"""

COMENZI_OPRIRE = {"exit", "stop", "ieși", "oprește-te", "opreste-te", "quit"}

# Cuvinte care pot înconjura comanda fără să-i schimbe sensul ("Jarvis, stop, te rog").
_UMPLUTURA_OPRIRE = {"jarvis", "hei", "te", "rog", "acum", "mulțumesc", "multumesc", "gata"}


def este_comanda_oprire(text: str) -> bool:
    """
    True doar dacă ÎNTREG enunțul e o comandă de oprire (eventual cu „Jarvis"/„te rog" în jur).
    FIX: înainte, orice enunț de până la 3 cuvinte care CONȚINEA „stop"/„exit"
    ("stop muzica", "pune stop", "ce e exit") închidea modul vocal.
    """
    cuvinte = [c.strip("!?.,;:\"'") for c in (text or "").strip().lower().split()]
    cuvinte = [c for c in cuvinte if c]
    if not cuvinte:
        return False
    esentiale = [c for c in cuvinte if c not in _UMPLUTURA_OPRIRE]
    return len(esentiale) == 1 and esentiale[0] in COMENZI_OPRIRE

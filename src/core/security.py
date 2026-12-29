"""
Barierele de Securitate și Validarea (Task 2.3) + Git Safety Net (Task 6.7)

Trei straturi de protecție:
1. BLACKLIST: pattern-uri de argumente care sunt blocate complet, indiferent
   de context. Niciodată nu ajung la subprocess.
2. CONFIRMARE: unelte marcate cu necesita_confirmare=True în @unealta cer
   aprobare explicită înainte de execuție.
3. GIT SAFETY NET (nou): chiar înainte de a aproba o acțiune care necesită
   confirmare, creăm automat un checkpoint Git neintruziv (git_safety.py).
   Dacă acțiunea aprobată strică ceva, ai un punct de recuperare, fără să
   fi cerut tu explicit asta.

Confirmarea are două moduri, comutabile din CONFIRMATION_MODE:
   - TEXT  (activ acum): întreabă în terminal, aștepți 'da'/'nu'
   - VOICE (Faza 3): va apela modulul audio când e implementat

Când implementezi Faza 3, caută comentariul "FAZA 3:" din această clasă
și înlocuiește blocul TEXT cu apelul la modulul tău audio.
"""

import re
import sys
import threading
from enum import Enum
from src.core.git_safety import creeaza_checkpoint

# ---- Modul de confirmare activ ----
# Schimbă asta în VOICE când implementezi Faza 3 audio
class ConfirmationMode(Enum):
    TEXT  = "text"
    VOICE = "voice"

CONFIRMATION_MODE = ConfirmationMode.TEXT

# Canal de confirmare PER THREAD: bucla vocală (alt thread decât bucla text) își înregistrează aici
# confirmarea vorbită, iar bucla text rămâne pe terminal. Uneltele rulează în același thread cu tura
# care le-a cerut (inclusiv sub-agenții), deci thread-local e suficient.
_canal = threading.local()


class canal_confirmare:
    """Context manager: `with canal_confirmare(fn): ...` — în blocul respectiv, cere_confirmare
    apelează fn(nume_functie, argumente) -> bool în locul input()."""

    def __init__(self, functie):
        self._functie = functie
        self._anterior = None

    def __enter__(self):
        self._anterior = getattr(_canal, "functie", None)
        _canal.functie = self._functie
        return self

    def __exit__(self, *exc):
        _canal.functie = self._anterior
        return False


# Oprire/restart sistem. Definit separat, ca să poată fi tratat diferit pentru
# unelte care primesc text liber (scrie_text) — vezi verifica_blacklist.
_PATTERN_OPRIRE = r"\b(shutdown|reboot|halt|poweroff)\b"
# Varianta "ca și comandă": la început de text / după ; & | newline, opțional cu sudo,
# sau prin systemctl. Nu prinde propoziții ca „trebuie să dau reboot la router".
_PATTERN_OPRIRE_CA_COMANDA = (
    r"(?:^|[;&|\n]\s*)(?:sudo\s+)?(?:shutdown|reboot|halt|poweroff)\b"
    r"|\bsystemctl\s+(?:\w+\s+)*(?:reboot|poweroff|halt|suspend|hibernate)\b"
)

# ---- Pattern-uri blocate complet (blacklist) ----
# Dacă vreun argument al unui apel de funcție conține unul din aceste
# pattern-uri, execuția e oprită imediat, fără confirmare, fără excepții.
# Sunt regex-uri, ca să prindem variante (rm -rf, rm -Rf, rm -r -f etc.)
BLACKLIST_PATTERNS = [
    # FIX: pattern-urile nu aveau limite de cuvânt, deci "halt" bloca
    # "asphalt", "rm -f" bloca "confirm -f"/"perform -rf", "exec " bloca
    # "execute"-uri etc. Acum (?<![\w-]) / \b ancorează la cuvânt întreg.
    # FIX: `-[rRfF]+` imediat după `rm` lăsa să treacă `rm -vrf`, `rm -v -rf`, `rm -iR`.
    r"(?<![\w-])rm\b[^\n;&|]*\s-\w*[rRfF]\w*",  # rm -rf, rm foo -rf și variante
    r"(?<![\w-])rm\b[^\n;&|]*\s--recursive",  # rm --recursive (indiferent de poziție)
    r":\s*\(\s*\)\s*\{.*\}",         # fork bomb
    r"\bmkfs\.",                    # formatare disc
    r"\bdd\s+if=",                  # dd (suprascrierea discului)
    r">\s*/dev/(sd|nvme|vd)",       # scriere directă pe disc
    r"\bchmod\b[^\n;&|]*\s0?777\b",          # permisiuni 777/0777 (indiferent de ordinea flagurilor)
    r"\bchown\s+-R.*root",          # schimbare owner la root recursiv
    r"\bsudo\s+rm\b",              # rm cu sudo
    _PATTERN_OPRIRE,  # oprire/restart sistem
    r"(?:^|[;&|]\s*)(?:sudo\s+)?passwd\b",  # comanda passwd (nu orice text cu "passwd")
    r"\b(useradd|userdel|usermod)\b",  # modificare utilizatori sistem
    r"\b(visudo|sudoers)\b",        # modificare privilegii sudo
    r"\bcrontab\s+-[re]",           # modificare cron jobs
    r"\b(iptables|nftables)\b",     # modificare firewall
    r"\bcurl\b.+\|\s*(bash|sh)\b",  # pipe curl direct în shell
    r"\bwget\b.+\|\s*(bash|sh)\b",  # pipe wget direct în shell
    r"(?:^|[;&|]\s*)(?:eval|exec)\s+",   # eval/exec ca și comandă shell
    r"\bbase64\s+(--decode|-d).*\|",  # decode base64 și pipe (ofuscare)
    # FIX: `.*-c` bloca și `python build.py -c 'cfg'` (-c e flag-ul scriptului).
    # Acum doar `-c` care aparține interpretorului (imediat după python + opțiuni).
    r"\bpython[\d.]*\s+(?:-[\w.]+\s+)*-\w*c\s+['\"]", # python -c "cod arbitrar"
    # FIX: înainte `\bsubprocess\b` bloca orice text cu cuvântul "subprocess";
    # acum doar apelurile efective.
    r"\bos\.system\s*\(|\bsubprocess\.(run|call|Popen|check_output|check_call)\b",
    # Adăugate: operații distructive neacoperite înainte
    r"(?<![\w-])--force(?:-with-lease)?\b",   # git push --force
    r"\bgit\s+reset\s+--hard\b",
    r"\bgit\s+clean\s+-\w*f",
    r"\bshred\b",
    # Adăugate: formele de mkfs/dd/interpretoare care ocoleau regulile de mai sus
    r"\bmkfs\b",                                   # mkfs fără punct (mkfs /dev/sdb1)
    r"\bdd\b[^\n]*\bof=/dev/",                      # dd of=/dev/... indiferent de ordinea argumentelor
    r"\b(node|nodejs|perl|ruby|php)\s+(?:-\w+\s+)*-[eE]\b",  # interpretor cu cod inline
    r"\bpython[\d.]*\s+(?:-[\w.]+\s+)*-\w*c\b",       # python -c, cu sau fără ghilimele
    r"\bfind\b.*\s-delete\b",
    r"\bfind\b.*-exec\s+rm\b",   # FIX: ocolea regula de mai sus
    # FIX: ocoliri ale regulilor de mai sus (--force, curl | bash, git reset --hard):
    r"\bgit\s+push\b[^\n]*\s-[a-z]*f[a-z]*(?:\s|$)",   # git push -f / -fu
    r"\bgit\s+push\b[^\n]*\s\+\S",                     # git push origin +main
    r"\b(?:curl|wget)\b.+\|\s*(?:sudo\s+(?:-\S+\s+)*)?(?:/\S*/)?(?:ba|z|da|k)?sh\b",  # | sudo bash, | /bin/sh
    r"\b(?:curl|wget)\b.+\|\s*(?:sudo\s+(?:-\S+\s+)*)?(?:/\S*/)?python[\d.]*\b",     # | python
    r"\bsudo\s+(?:-\S+\s+)*(?:/\S*/)?(?:ba|z|da|k)?sh\b",   # sudo bash / sudo -E sh
    r"\bsudo\s+(?:su|-[si])\b",                        # sudo su / sudo -s / sudo -i
    r"\bgit\s+branch\s+-[a-z]*(?-i:D)\b",              # git branch -D (nu și -d, cel sigur)
    r"\bgit\s+(?:checkout|restore)\s+(?:--\s+)?\.(?:\s|$)",   # git checkout . / git restore .
    # Adăugate: operații distructive care nu erau acoperite (scrie_text / unelte de developer)
    r"\bkill\b[^\n;&|]*\s-1(?:\s|$)",                  # kill -9 -1 (omoară toate procesele utilizatorului)
    r"\b(?:pkill|killall)\b",                           # oprire proces după nume (Xorg, sshd etc.)
    r"\btruncate\s",                                    # golește fișiere
    r">>?\s*(?:~|\$HOME|/home/[^\s/]+)/\.\w+",           # suprascriere/append în fișiere ascunse (~/.bashrc, ~/.ssh)
    r">>?\s*/(?:etc|boot|usr|bin|sbin|lib\w*)/",          # scriere în directoare de sistem
    r"\bsystemctl\s+(?!--user)(?:\w+\s+)*(?:stop|disable|mask)\b",  # oprire servicii de sistem (nu --user)
    r"\bmv\b[^\n;&|]*\s/dev/null\b",                    # mv ceva /dev/null (distruge fișierul)
    r"(?:^|[;&|]\s*)(?:/\S*/)?(?:ba|z|da|k)?sh\s+-c\b",   # sh -c / bash -c
    r"\benv\s+(?:\S+\s+)*(?:/\S*/)?(?:ba|z|da|k)?sh\b",   # env sh / env bash
    r"\bxargs\s+[^\n;&|]*\brm\b",                         # xargs rm
    r"\bawk\b[^\n;&|]*\bsystem\s*\(",                     # awk 'BEGIN{system(...)}'
    r"\bnc\b[^\n;&|]*\s-e\b",                             # nc -e (reverse shell)
    r"\bkill\b[^\n;&|]*\s(?:-9\s+)?1(?:\s|$)",            # kill -9 1 (init/PID 1)
    r"\b(?:mv|scp)\b[^\n;&|]*(?:~|\$HOME|/home/[^\s/]+)?/\.ssh\b",  # mutare/exfiltrare ~/.ssh
    r"\bgit\s+stash\s+(?:drop|clear)\b",                  # ștergere ireversibilă stash
]

# Pre-compilăm regex-urile o dată la import, nu la fiecare apel
_BLACKLIST_COMPILED = [re.compile(p, re.IGNORECASE) for p in BLACKLIST_PATTERNS]
_OPRIRE_CA_COMANDA_COMPILAT = re.compile(_PATTERN_OPRIRE_CA_COMANDA, re.IGNORECASE)

# ---- Unelte pentru care Git Safety Net-ul NU are sens ----
# Checkpoint-ul Git protejează fișierele din repo — n-are rost să facem
# un `git stash create` înainte de acțiuni care nu ating deloc filesystem-ul
# repo-ului (ex: click pe ecran, ștergere eveniment din Google Calendar).
# Îl păstrăm activ pentru orice altceva marcat necesita_confirmare=True,
# ca plasă implicită — mai bine un checkpoint în plus, nederanjant, decât
# unul lipsă exact când ai avea nevoie de el.
_FUNCTII_FARA_SAFETY_NET = {
    "click_la_pozitie", "scrie_text", "apasa_tasta",
    "sterge_eveniment", "creeaza_eveniment",
}


# FIX: blacklist-ul scana TOATE argumentele, deci text liber legitim era blocat
# (git commit -m \"fix shutdown handler\", eveniment \"Reboot router\", căutarea
# \"cum fac shutdown\", sarcina dată unui sub-agent). Parametrii de mai jos sunt
# text liber, nu comenzi: nu se scanează. Sub-agenții își trec oricum uneltele
# prin securitate la execuție.
_PARAMETRI_TEXT_LIBER = {
    "git_commit": {"mesaj"}, "git_stash": {"mesaj"},
    "creeaza_eveniment": {"titlu", "descriere"},
    "cauta_web": {"interogare"},
    "porneste_job_fundal": {"descriere"},
    "deleaga_agent_software": {"sarcina"},
    "deleaga_agent_devops": {"sarcina"},
    "deleaga_agent_cercetare": {"sarcina"},
    "gaseste_pe_ecran": {"element"}, "vezi_ecranul": {"intrebare"},
    # FIX: calea e pasată lui `code` ca argument (cu `--`), nu interpretată de shell:
    # „halt.py" nu trebuie blocat ca „halt".
    "deschide_vscode": {"cale"},
    # FIX: nume de fișiere/branch-uri/foldere ("halt.py", "fix/shutdown-bug") erau blocate ca
    # „shutdown/halt". Sunt trimise ca argumente separate (fără shell), nu interpretate ca comandă.
    "git_add": {"fisiere"}, "git_checkout": {"branch"},
    "git_push": {"remote", "branch"}, "porneste_server_http": {"folder"},
}

# Unelte care tastează text liber: oprirea sistemului se blochează doar când textul
# arată a COMANDĂ (restul pattern-urilor rămân active — tastarea într-un terminal e vector de atac).
_UNELTE_TEXT_TASTAT = {"scrie_text"}


def verifica_blacklist(nume_functie: str, argumente: dict) -> tuple[bool, str]:
    """
    Verifică dacă argumentele unui apel de funcție conțin pattern-uri periculoase.

    Returnează:
        (True, "") dacă apelul e curat
        (False, motiv) dacă e blocat
    """
    exceptate = _PARAMETRI_TEXT_LIBER.get(nume_functie, set())
    text_de_verificat = " ".join(
        str(v) for k, v in argumente.items() if k not in exceptate
    )

    for pattern in _BLACKLIST_COMPILED:
        if nume_functie in _UNELTE_TEXT_TASTAT and pattern.pattern == _PATTERN_OPRIRE:
            pattern = _OPRIRE_CA_COMANDA_COMPILAT
        if pattern.search(text_de_verificat):
            return False, (
                f"Apelul funcției '{nume_functie}' cu argumentele "
                f"{argumente} a fost blocat de securitate: "
                f"pattern periculos detectat ({pattern.pattern!r})."
            )

    return True, ""


def cere_confirmare(nume_functie: str, argumente: dict) -> bool:
    """
    Cere confirmare explicită înainte de a executa o acțiune marcată
    ca periculoasă. Returnează True dacă utilizatorul aprobă, False altfel.

    Modul activ: CONFIRMATION_MODE (TEXT sau VOICE).
    """
    mesaj = (
        f"\n⚠️  Jarvis dorește să execute: {nume_functie}({argumente})\n"
        f"    Această acțiune necesită confirmare. Aprobi? "
    )

    # Canal înregistrat pentru thread-ul curent (ex: bucla vocală) are prioritate.
    functie_canal = getattr(_canal, "functie", None)
    if functie_canal is not None:
        print(mesaj)
        try:
            return bool(functie_canal(nume_functie, argumente))
        except Exception as e:
            print(f"[Securitate] Canalul de confirmare a eșuat ({e}) — acțiune refuzată.")
            return False

    if CONFIRMATION_MODE == ConfirmationMode.TEXT:
        return _confirmare_text(mesaj)

    elif CONFIRMATION_MODE == ConfirmationMode.VOICE:
        # FAZA 3: înlocuiește această linie cu apelul la modulul tău audio
        # from src.audio.output import spune_text
        # from src.audio.input import asculta_confirmare
        # spune_text(mesaj)
        # return asculta_confirmare()  # returnează True dacă userul zice "da"
        print("[VOICE mode nu e implementat încă, folosesc TEXT ca fallback]")
        return _confirmare_text(mesaj)


def _confirmare_text(mesaj: str) -> bool:
    """Confirmare simplă prin input în terminal."""
    # FIX: în server/widget (fără terminal) input() bloca thread-ul sau
    # arunca EOFError. Fără canal de confirmare, refuzăm (fail closed).
    if not sys.stdin or not sys.stdin.isatty():
        print("[Securitate] Nu există terminal pentru confirmare — acțiune refuzată.")
        return False
    while True:
        try:
            raspuns = input(mesaj + "[da/nu]: ").strip().lower()
        except EOFError:
            return False
        if raspuns in ("da", "d", "yes", "y"):
            return True
        if raspuns in ("nu", "n", "no"):
            print("Acțiune anulată de utilizator.")
            return False
        print("Răspuns invalid. Scrie 'da' sau 'nu'.")


def trece_prin_securitate(
    nume_functie: str,
    argumente: dict,
    necesita_confirmare: bool = False,
) -> tuple[bool, str]:
    """
    Punctul unic de intrare pentru toate verificările de securitate.
    Apelat din agent.py înainte de orice ruleaza_functie().

    Ordinea pașilor:
        1. Blacklist — blocare imediată, fără confirmare
        2. Confirmare explicită (dacă unealta e marcată)
        3. Git Safety Net — checkpoint automat, DUPĂ ce utilizatorul a
           aprobat, chiar înainte de execuția efectivă. Neintruziv,
           silențios — nu cere el însuși nicio confirmare.

    Returnează:
        (True, "")       -> execuție aprobată, continuă normal
        (False, motiv)   -> execuție blocată, motiv e trimis înapoi la model
    """
    # Pasul 1: blacklist — blocare imediată, fără confirmare
    curat, motiv = verifica_blacklist(nume_functie, argumente)
    if not curat:
        return False, motiv

    # Pasul 2: confirmare — doar dacă unealta e marcată ca periculoasă
    if necesita_confirmare:
        aprobat = cere_confirmare(nume_functie, argumente)
        if not aprobat:
            return False, f"Utilizatorul a refuzat execuția funcției '{nume_functie}'."

        # Pasul 3: Git Safety Net — checkpoint automat, silențios, doar
        # pentru acțiuni unde chiar are sens (nu ating repo-ul altfel)
        if nume_functie not in _FUNCTII_FARA_SAFETY_NET:
            # FIX: checkpoint-ul se făcea mereu în directorul curent, nu în repo-ul
            # pe care operează unealta (parametrul `cale_repo`).
            # FIX 2: porneste_job_fundal primește `director`, nu `cale_repo` -> checkpoint în repo-ul greșit.
            cale_repo = argumente.get("cale_repo") or argumente.get("director") or "."
            creeaza_checkpoint(motiv=f"înainte de {nume_functie}({argumente})", cale_repo=str(cale_repo))

    return True, ""
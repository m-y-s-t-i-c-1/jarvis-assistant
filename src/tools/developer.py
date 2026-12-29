"""
Developer Workspace (Task 2.5)

Macro-uri pentru fluxul de lucru zilnic:
1. VS Code  — deschide fișiere/foldere, proiecte recente
2. Server HTTP local — pornește/oprește python -m http.server
3. Git — status, log, branch management, commit, push, stash

Comenzile distructive (commit, push, merge, stash drop) au
necesita_confirmare=True și trec prin mecanismul din Task 2.3.
"""

import re
import subprocess
import shlex
import os
import signal
import sys
from src.core.registry import unealta

# ---- PID-ul serverului HTTP activ (dacă e pornit) ----
# Îl ținem în memorie ca să-l putem opri la cerere.
_server_pid: int | None = None
_server_port: int | None = None
_server_proc: "subprocess.Popen | None" = None  # păstrat ca să putem face poll()/wait() (evită procese zombie)


# ==============================================================
# VS CODE
# ==============================================================

@unealta(
    description=(
        "Deschide VS Code. Poate deschide: directorul curent (fără argument), "
        "un fișier specific, sau un folder/proiect specific. "
        "Folosește când utilizatorul zice 'deschide editorul', "
        "'deschide VS Code', 'deschide fișierul X în editor' etc."
    ),
    parameters={
        "cale": {
            "type": "STRING",
            "description": (
                "Calea fișierului sau folderului de deschis. "
                "Lasă gol sau trimite '.' pentru directorul curent."
            ),
            "optional": True,
        }
    },
)
def deschide_vscode(cale: str = "."):
    """Deschide VS Code la calea specificată."""
    cale = (cale or "").strip() or "."
    # FIX: o cale care începe cu '-' ar fi interpretată de `code` ca opțiune (--install-extension etc.)
    if cale.startswith("-"):
        return f"Cale invalidă: '{cale}' nu poate începe cu '-'."

    try:
        subprocess.Popen(
            ["code", "--", cale],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return f"VS Code deschis la '{cale}'."
    except FileNotFoundError:
        return (
            "Comanda 'code' nu a fost găsită. Verifică dacă VS Code e instalat "
            "și dacă 'code' e în PATH (în VS Code: Ctrl+Shift+P → "
            "'Shell Command: Install code command in PATH')."
        )
    except Exception as e:
        return f"Eroare la deschiderea VS Code: {str(e)}"


# ==============================================================
# SERVER HTTP LOCAL
# ==============================================================

_DIRECTOARE_SENSIBILE = {".ssh", ".gnupg", ".aws", ".kube", ".docker", ".config", ".jarvis", ".git"}
_FISIERE_SENSIBILE = {".env", "token.json", "credentials.json", "id_rsa", "id_ed25519"}
_EXTENSII_SENSIBILE = (".pem", ".key", ".p12", ".pfx")


def _e_nume_sensibil(nume: str) -> bool:
    if nume == ".env.example":
        return False
    return (
        nume in _FISIERE_SENSIBILE
        or nume.startswith(".env.")
        or nume.endswith(_EXTENSII_SENSIBILE)
    )


def _folder_sensibil(folder: str) -> str:
    """Motivul pentru care un folder NU trebuie servit prin HTTP ('' dacă e ok)."""
    from src.core.config import RADACINA

    f = os.path.realpath(folder)
    acasa = os.path.realpath(os.path.expanduser("~"))
    radacina = os.path.realpath(str(RADACINA))
    if f == os.path.sep:
        return "e rădăcina sistemului de fișiere."
    if f == acasa:
        return "e folderul home (conține chei și configurări private)."
    if f == radacina or radacina.startswith(f + os.path.sep):
        return "conține rădăcina proiectului Jarvis (.env, token.json)."
    if any(parte in _DIRECTOARE_SENSIBILE for parte in f.split(os.path.sep)):
        return "e un director cu date private."
    try:
        adancime_baza = f.count(os.path.sep)
        for rad, dirs, fisiere in os.walk(f, followlinks=False):
            # Verificăm symlink-uri către directoare/fișiere sensibile
            for nume in dirs + fisiere:
                cale_elem = os.path.join(rad, nume)
                if os.path.islink(cale_elem):
                    tinta = os.path.realpath(cale_elem)
                    if (
                        tinta == acasa
                        or any(p in _DIRECTOARE_SENSIBILE for p in tinta.split(os.path.sep))
                        or _e_nume_sensibil(os.path.basename(tinta))
                    ):
                        return "conține un symlink către un director/fișier privat."
            if set(dirs) & (_DIRECTOARE_SENSIBILE - {".git"}):
                return "conține un subdirector cu date private (.ssh/.aws/.env...)."
            if any(_e_nume_sensibil(fn) for fn in fisiere):
                return "conține fișiere secrete (.env* / chei / certificate)."
            # Limităm adâncimea și sărim peste directoare mari de dependențe și .git
            if rad.count(os.path.sep) - adancime_baza >= 3:
                dirs.clear()
            else:
                dirs[:] = [d for d in dirs if d not in {".git", "node_modules", ".venv", "venv", "__pycache__"}]
    except OSError:
        return "nu pot verifica conținutul."
    return ""


_SCRIPT_SERVER_HTTP = """
import functools, http.server, posixpath, sys, urllib.parse
DIR_BLOCATE = {'.git', '.ssh', '.gnupg', '.aws', '.kube', '.docker', '.jarvis'}
FIS_BLOCATE = {'.env', 'token.json', 'credentials.json', 'id_rsa', 'id_ed25519'}
EXT_BLOCATE = ('.pem', '.key', '.p12', '.pfx')
def _sensibil(p):
    if p == '.env.example': return False
    return p in DIR_BLOCATE or p in FIS_BLOCATE or p.startswith('.env.') or p.endswith(EXT_BLOCATE)
class HandlerSigur(http.server.SimpleHTTPRequestHandler):
    def _e_blocat(self):
        cale = urllib.parse.unquote(self.path.split('?', 1)[0].split('#', 1)[0])
        parti = [p for p in posixpath.normpath(cale).split('/') if p and p != '.']
        return any(_sensibil(p) for p in parti)
    def do_GET(self):
        if self._e_blocat(): self.send_error(404); return
        super().do_GET()
    def do_HEAD(self):
        if self._e_blocat(): self.send_error(404); return
        super().do_HEAD()
port, folder = int(sys.argv[1]), sys.argv[2]
handler = functools.partial(HandlerSigur, directory=folder)
http.server.ThreadingHTTPServer(('127.0.0.1', port), handler).serve_forever()
""".strip()


@unealta(
    description=(
        "Pornește un server HTTP local folosind Python. Util pentru a servi "
        "fișiere HTML/CSS/JS local în browser. Folosește când utilizatorul zice "
        "'pornește serverul', 'vreau să văd site-ul local', 'servește folderul X' etc."
    ),
    parameters={
        "port": {
            "type": "INTEGER",
            "description": "Portul pe care să ruleze serverul. Default: 8000.",
            "optional": True,
        },
        "folder": {
            "type": "STRING",
            "description": (
                "Folderul de servit. Default: directorul curent. "
                "Trimite calea absolută sau relativă."
            ),
            "optional": True,
        },
    },
    # FIX: orice folder putea fi servit fără aprobare (un text injectat din web/calendar putea
    # expune ~/.ssh sau .env). Acum cere confirmare și refuză folderele sensibile.
    necesita_confirmare=True,
)
def porneste_server_http(port: int = 8000, folder: str = "."):
    """Pornește python -m http.server în fundal."""
    global _server_pid, _server_port, _server_proc

    # FIX: dacă serverul a murit extern, _server_pid rămânea setat pe vecie
    # și "deja activ" bloca orice pornire nouă.
    if _server_proc is not None and _server_proc.poll() is not None:
        _server_pid = None
        _server_port = None
        _server_proc = None

    if _server_pid is not None:
        return (
            f"Un server HTTP e deja activ pe PID {_server_pid}. "
            f"Oprește-l mai întâi cu 'opreste_server_http' înainte să pornești altul."
        )

    # FIX: Gemini trimite numerele JSON ca float (8000.0) -> "8000.0" nu e
    # port valid, serverul murea imediat, dar se raporta "pornit".
    try:
        port = int(port)
    except (TypeError, ValueError):
        return f"Port invalid: {port!r}."
    if not 1 <= port <= 65535:
        return f"Port invalid: {port} (trebuie între 1 și 65535)."

    folder = os.path.realpath(os.path.expanduser(folder))
    if not os.path.isdir(folder):
        return f"Folderul '{folder}' nu există."
    motiv_refuz = _folder_sensibil(folder)
    if motiv_refuz:
        return f"Refuz să servesc '{folder}': {motiv_refuz}"

    try:
        # FIX: "python" nu există pe multe sisteme (doar "python3");
        # sys.executable e interpretorul care rulează deja Jarvis.
        proces = subprocess.Popen(
            # FIX: fără --bind, http.server ascultă pe TOATE interfețele (0.0.0.0);
            # în plus, un handler propriu blochează cu 404 /.git/*, /.env etc.
            [sys.executable, "-c", _SCRIPT_SERVER_HTTP, str(port), folder],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        # Dacă portul e ocupat, procesul moare în ~0.3s — nu raportăm succes fals.
        try:
            proces.wait(timeout=0.7)
            return (f"Serverul nu a putut porni pe portul {port} "
                    f"(cod ieșire {proces.returncode}) — probabil e ocupat.")
        except subprocess.TimeoutExpired:
            pass
        _server_proc = proces
        _server_pid = proces.pid
        _server_port = port
        return (
            f"Server HTTP pornit pe http://localhost:{port} "
            f"(servește '{folder}', PID {_server_pid})."
        )
    except Exception as e:
        return f"Eroare la pornirea serverului: {str(e)}"


@unealta(
    description=(
        "Oprește serverul HTTP local dacă rulează. "
        "Folosește când utilizatorul zice 'oprește serverul', 'închide serverul HTTP' etc."
    ),
    necesita_confirmare=False,  # oprirea serverului propriu nu e distructivă
)
def opreste_server_http():
    """Oprește serverul HTTP local pornit de Jarvis."""
    global _server_pid, _server_port, _server_proc

    if _server_pid is None:
        return "Nu există niciun server HTTP activ pornit de Jarvis."

    try:
        pid_oprit = _server_pid
        if _server_proc is not None and _server_proc.poll() is None:
            _server_proc.terminate()
            try:
                _server_proc.wait(timeout=3)   # recoltăm procesul, fără zombie
            except subprocess.TimeoutExpired:
                _server_proc.kill()
                _server_proc.wait(timeout=3)  # FIX: fără wait() rămânea proces zombie
        elif _server_proc is None:
            os.kill(_server_pid, signal.SIGTERM)
        _server_pid = None
        _server_port = None
        _server_proc = None
        return f"Server HTTP (PID {pid_oprit}) oprit."
    except ProcessLookupError:
        _server_pid = None
        _server_port = None
        _server_proc = None
        return "Serverul nu mai era activ (probabil s-a închis singur)."
    except Exception as e:
        return f"Eroare la oprirea serverului: {str(e)}"


@unealta(
    description="Returnează statusul serverului HTTP local — dacă rulează și pe ce port.",
)
def status_server_http():
    """Verifică dacă serverul HTTP local e activ."""
    global _server_pid, _server_port, _server_proc
    if _server_pid is None:
        return "Niciun server HTTP activ."

    # FIX: os.kill(pid, 0) raportează "activ" și pentru procese zombie, iar
    # starea nu se reseta când serverul murea. Folosim poll() pe Popen.
    if _server_proc is not None and _server_proc.poll() is not None:
        pid_mort = _server_pid
        _server_pid = None
        _server_port = None
        _server_proc = None
        return f"Serverul (PID {pid_mort}) nu mai rulează (s-a închis extern)."
    port_info = f" pe portul {_server_port}" if _server_port is not None else ""
    return f"Server HTTP activ{port_info} (PID {_server_pid})."


# ==============================================================
# GIT
# ==============================================================

def _arg_sigur(valoare: str, nume: str) -> str:
    """FIX: refuză valori care încep cu '-' — ar fi interpretate de git ca opțiuni
    (--orphan, -A, --force etc.), nu ca branch/remote/fișier."""
    if valoare and valoare.startswith("-"):
        raise ValueError(f"Valoare invalidă pentru '{nume}': nu poate începe cu '-'.")
    return valoare


def _branch_sigur(valoare: str) -> str:
    """
    Acceptă doar un nume simplu de branch. `remote` și `branch` nu trec prin blacklist, iar git dă sens
    special unor valori care nu încep cu '-': '+main' (force push), ':main' (șterge branch-ul remote),
    '.' (la checkout: aruncă modificările necomise).
    """
    if not valoare:
        raise ValueError("Valoare invalidă pentru 'branch': nu poate fi goală.")
    _arg_sigur(valoare, "branch")
    try:
        ref_ok = subprocess.run(
            ["git", "check-ref-format", f"refs/heads/{valoare}"], capture_output=True
        ).returncode == 0
    except FileNotFoundError:
        raise ValueError("Comanda 'git' nu este instalată sau nu se află în PATH.")
    if valoare.startswith("+") or not ref_ok:
        raise ValueError(f"Nume de branch invalid: '{valoare}'.")
    return valoare


def _remote_sigur(valoare: str) -> str:
    """Doar numele unui remote configurat (ex. 'origin'), nu URL-uri sau căi."""
    _arg_sigur(valoare, "remote")
    if not re.fullmatch(r"\w[\w.-]*", valoare):
        raise ValueError(f"Nume de remote invalid: '{valoare}'.")
    return valoare


def _ruleaza_git(args: list[str], cale_repo: str = ".", timeout: int = 30) -> str:
    """Helper intern — rulează o comandă git și returnează outputul."""
    # FIX: pentru un director inexistent subprocess ridică FileNotFoundError, iar mesajul
    # „Git nu e instalat" îl făcea pe model să-ți ceară să instalezi Git.
    if not os.path.isdir(os.path.abspath(cale_repo)):
        return f"Directorul '{os.path.abspath(cale_repo)}' nu există."
    try:
        rezultat = subprocess.run(
            ["git"] + args,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=os.path.abspath(cale_repo),
            # Fără terminal: altfel un push fără credențiale cere parola direct pe /dev/tty și se
            # amestecă cu input()-ul lui Jarvis (sau blochează până la timeout). Eșuează imediat.
            stdin=subprocess.DEVNULL,
            env={**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_EDITOR": "true"},
        )
        output = rezultat.stdout.strip()
        eroare = rezultat.stderr.strip()

        if rezultat.returncode != 0:
            return f"Eroare git: {eroare or output}"

        return output or "Comandă executată (fără output)."
    except FileNotFoundError:
        return "Git nu e instalat sau nu e în PATH."
    except subprocess.TimeoutExpired:
        return "Comanda git a durat prea mult și a fost întreruptă."
    except Exception as e:
        return f"Eroare la rularea git: {str(e)}"


@unealta(
    description=(
        "Returnează statusul curent al repo-ului git: fișiere modificate, "
        "staged, untracked. Folosește pentru 'ce am modificat?', 'git status' etc."
    ),
    parameters={
        "cale_repo": {
            "type": "STRING",
            "description": "Calea repo-ului. Default: directorul curent.",
            "optional": True,
        }
    },
    max_linii=50,
)
def git_status(cale_repo: str = "."):
    return _ruleaza_git(["status"], cale_repo)


@unealta(
    description=(
        "Afișează istoricul de commit-uri git. Returnează ultimele N commit-uri "
        "cu hash, autor, dată și mesaj. Folosește pentru 'ce am făcut recent?', "
        "'arată-mi commit-urile', 'git log' etc."
    ),
    parameters={
        "numar": {
            "type": "INTEGER",
            "description": "Câte commit-uri să afișeze. Default: 10.",
            "optional": True,
        },
        "cale_repo": {
            "type": "STRING",
            "description": "Calea repo-ului. Default: directorul curent.",
            "optional": True,
        },
    },
    max_linii=40,
)
def git_log(numar: int = 10, cale_repo: str = "."):
    # FIX: Gemini poate trimite 5.0 -> `--max-count=5.0` e respins de git
    try:
        numar = max(1, min(int(numar), 200))
    except (TypeError, ValueError):
        numar = 10
    return _ruleaza_git(
        ["log", f"--max-count={numar}", "--oneline", "--decorate"],
        cale_repo
    )


@unealta(
    description=(
        "Listează branch-urile git disponibile (locale și remote). "
        "Marchează branch-ul curent. Folosește pentru 'pe ce branch sunt?', "
        "'ce branch-uri am?', 'arată branch-urile' etc."
    ),
    parameters={
        "cale_repo": {
            "type": "STRING",
            "description": "Calea repo-ului. Default: directorul curent.",
            "optional": True,
        }
    },
    max_linii=30,
)
def git_branches(cale_repo: str = "."):
    return _ruleaza_git(["branch", "-a"], cale_repo)


@unealta(
    description=(
        "Schimbă branch-ul activ sau creează unul nou. "
        "Folosește pentru 'treci pe branch-ul X', 'creează branch Y', "
        "'checkout la main' etc."
    ),
    parameters={
        "branch": {
            "type": "STRING",
            "description": "Numele branch-ului de activat.",
        },
        "creeaza_nou": {
            "type": "STRING",
            "description": "Dacă 'da', creează branch-ul dacă nu există (-b).",
            "optional": True,
        },
        "cale_repo": {
            "type": "STRING",
            "description": "Calea repo-ului. Default: directorul curent.",
            "optional": True,
        },
    },
    necesita_confirmare=True,
)
def git_checkout(branch: str, creeaza_nou: str = "nu", cale_repo: str = "."):
    args = ["checkout"]
    if str(creeaza_nou).strip().lower() in ("da", "yes", "true"):
        args.append("-b")
    # "--" la final: git tratează valoarea doar ca branch/revizie, niciodată ca o cale de restaurat.
    args += [_branch_sigur(branch), "--"]
    return _ruleaza_git(args, cale_repo)


@unealta(
    description=(
        "Adaugă fișiere la staging (git add). Folosește înainte de commit. "
        "Trimite '.' pentru a adăuga toate fișierele modificate."
    ),
    parameters={
        "fisiere": {
            "type": "STRING",
            "description": "Fișierele de adăugat. '.' pentru toate.",
        },
        "cale_repo": {
            "type": "STRING",
            "description": "Calea repo-ului. Default: directorul curent.",
            "optional": True,
        },
    },
    necesita_confirmare=True,
)
def git_add(fisiere: str = ".", cale_repo: str = "."):
    # FIX: \"a.py b.py\" era trimis ca UN singur pathspec -> \"did not match any files\"
    try:
        parti = shlex.split(fisiere or ".")
    except ValueError as e:
        return f"Eroare la parsarea numelor de fișiere: {e}"
    cai = [_arg_sigur(f, "fisiere") for f in parti] or ["."]
    return _ruleaza_git(["add", "--", *cai], cale_repo)


@unealta(
    description=(
        "Creează un commit git cu mesajul specificat. "
        "Asigură-te că ai rulat git_add înainte. "
        "Folosește pentru 'commit cu mesajul X', 'salvează modificările' etc."
    ),
    parameters={
        "mesaj": {
            "type": "STRING",
            "description": "Mesajul commit-ului.",
        },
        "cale_repo": {
            "type": "STRING",
            "description": "Calea repo-ului. Default: directorul curent.",
            "optional": True,
        },
    },
    necesita_confirmare=True,
)
def git_commit(mesaj: str, cale_repo: str = "."):
    return _ruleaza_git(["commit", "-m", mesaj], cale_repo)


@unealta(
    description=(
        "Trimite commit-urile locale pe remote (git push). "
        "Folosește pentru 'push', 'trimite pe GitHub', 'urcă modificările' etc."
    ),
    parameters={
        "remote": {
            "type": "STRING",
            "description": "Remote-ul destinație. Default: origin.",
            "optional": True,
        },
        "branch": {
            "type": "STRING",
            "description": "Branch-ul de push. Default: branch-ul curent.",
            "optional": True,
        },
        "cale_repo": {
            "type": "STRING",
            "description": "Calea repo-ului. Default: directorul curent.",
            "optional": True,
        },
    },
    necesita_confirmare=True,
)
def git_push(remote: str = "origin", branch: str = "", cale_repo: str = "."):
    # FIX: parametrul opțional vine uneori ca șir gol -> `git push ""` eșua.
    args = ["push", _remote_sigur((remote or "").strip() or "origin")]
    branch_curat = (branch or "").strip()
    if branch_curat:
        args.append(_branch_sigur(branch_curat))
    # Un push poate dura peste 30 s (repo mare / rețea lentă); întreruperea lui la jumătate e mai rea.
    return _ruleaza_git(args, cale_repo, timeout=120)


@unealta(
    description=(
        "Salvează temporar modificările nestagiate în stash (git stash). "
        "Util când vrei să schimbi branch-ul fără să pierzi munca în curs."
    ),
    parameters={
        "mesaj": {
            "type": "STRING",
            "description": "Mesaj descriptiv pentru stash (opțional).",
            "optional": True,
        },
        "cale_repo": {
            "type": "STRING",
            "description": "Calea repo-ului. Default: directorul curent.",
            "optional": True,
        },
    },
    necesita_confirmare=True,
)
def git_stash(mesaj: str = "", cale_repo: str = "."):
    args = ["stash", "push"]
    if mesaj:
        args += ["-m", mesaj]
    return _ruleaza_git(args, cale_repo)


@unealta(
    description=(
        "Aplică ultimul stash salvat (git stash pop). "
        "Restaurează modificările salvate anterior cu git_stash."
    ),
    parameters={
        "cale_repo": {
            "type": "STRING",
            "description": "Calea repo-ului. Default: directorul curent.",
            "optional": True,
        }
    },
    necesita_confirmare=True,
)
def git_stash_pop(cale_repo: str = "."):
    return _ruleaza_git(["stash", "pop"], cale_repo)
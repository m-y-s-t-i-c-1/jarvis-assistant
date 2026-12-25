"""
Execuția Asincronă și Gestionarea Joburilor în Fundal (Task 2.8)

Permite rularea unor comenzi lungi (subprocess) într-un thread separat,
fără să blocheze conversația. Jarvis poate continua să răspundă la
întrebări cât timp un job rulează, și anunță proactiv când se termină.

Arhitectură:
    - JobManager ține evidența tuturor joburilor (id, status, rezultat).
    - Fiecare job rulează într-un thread separat (subprocess.run e blocant
      DOAR în acel thread, nu blochează main thread-ul unde rulează agent_loop).
    - Un thread "watcher" separat verifică periodic joburile terminate
      și le afișează proactiv în terminal, chiar dacă utilizatorul e la input().

Notă despre UX în terminal: anunțul proactiv poate întrerupe vizual linia
de input curentă a utilizatorului. E un compromis acceptat — în Faza 5
(UI web) asta se rezolvă elegant cu WebSockets; în terminal e inerent.
"""

import threading
import subprocess
import tempfile
import signal
import os
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum


# Câte caractere păstrăm din finalul stdout/stderr la un job eșuat (sub limita de 8000 din registry).
_MAX_CHARS_EROARE = 2000
_MAX_CHARS_SUCCES = 8000     # FIX: ieșirea unui job reușit se păstra integral (poate fi uriașă)
_MAX_JOBURI_PASTRATE = 100   # FIX: joburile terminate și anunțate nu erau șterse niciodată


class StatusJob(Enum):
    IN_DESFASURARE = "în desfășurare"
    TERMINAT = "terminat"
    EROARE = "eroare"


@dataclass
class Job:
    id: str
    descriere: str
    status: StatusJob = StatusJob.IN_DESFASURARE
    rezultat: str = ""
    anuntat: bool = False  # True după ce watcher-ul l-a afișat proactiv


class JobManager:
    """
    Ține evidența tuturor joburilor pornite. Thread-safe prin lock,
    pentru că main thread-ul (agent_loop) și watcher thread-ul îl
    accesează concurent.
    """

    def __init__(self):
        self._joburi: dict[str, Job] = {}
        self._lock = threading.Lock()

    def porneste_job(self, comanda: list[str], descriere: str, cwd: str = ".") -> str:
        """
        Pornește o comandă într-un thread separat. Returnează imediat ID-ul
        jobului, fără să aștepte finalizarea.
        """
        job_id = str(uuid.uuid4())[:8]  # ID scurt, suficient pentru uz uman
        job = Job(id=job_id, descriere=descriere)

        with self._lock:
            self._joburi[job_id] = job
            self._curata_joburi_vechi()

        thread = threading.Thread(
            target=self._ruleaza_in_fundal,
            args=(job_id, comanda, cwd),
            daemon=True,  # nu blochează închiderea programului
        )
        thread.start()

        return job_id

    def _curata_joburi_vechi(self):
        """Elimină cele mai vechi joburi terminate ȘI anunțate, peste limita păstrată.
        Apelat cu self._lock deja ținut."""
        if len(self._joburi) <= _MAX_JOBURI_PASTRATE:
            return
        for jid in list(self._joburi):
            if len(self._joburi) <= _MAX_JOBURI_PASTRATE:
                break
            j = self._joburi[jid]
            if j.status != StatusJob.IN_DESFASURARE and j.anuntat:
                del self._joburi[jid]

    @staticmethod
    def _coada(fisier, max_chars: int) -> str:
        """Ultimele `max_chars` caractere dintr-un fișier temporar (fără să-l încarce integral)."""
        fisier.flush()
        dimensiune = fisier.seek(0, os.SEEK_END)
        fisier.seek(max(0, dimensiune - max_chars * 4))
        text = fisier.read().decode("utf-8", errors="replace")
        return text.strip()[-max_chars:]

    def _ruleaza_in_fundal(self, job_id: str, comanda: list[str], cwd: str):
        """Execută efectiv comanda. Rulează în thread-ul dedicat jobului."""
        try:
            # FIX: subprocess.run(timeout=...) omora doar procesul direct; copiii lui (npm -> node,
            # make -> gcc) rămâneau orfani. Rulăm într-o sesiune nouă și omorâm tot grupul.
            # Ieșirea merge în fișiere temporare, ca un job zgomotos să nu umple memoria.
            with tempfile.TemporaryFile() as f_out, tempfile.TemporaryFile() as f_err:
                proc = subprocess.Popen(
                    comanda,
                    stdout=f_out,
                    stderr=f_err,
                    cwd=cwd or ".",
                    start_new_session=(os.name == "posix"),
                )
                try:
                    cod = proc.wait(timeout=600)  # 10 minute — plasă de siguranță pentru joburi blocate
                except subprocess.TimeoutExpired:
                    self._omoara_grupul(proc)
                    raise

                stdout = self._coada(f_out, _MAX_CHARS_SUCCES)
                stderr = self._coada(f_err, _MAX_CHARS_EROARE)

            with self._lock:
                job = self._joburi[job_id]
                if cod == 0:
                    job.status = StatusJob.TERMINAT
                    job.rezultat = stdout or "Comandă executată cu succes."
                else:
                    job.status = StatusJob.EROARE
                    # FIX: se păstra doar stderr, dar pytest, tsc etc. scriu erorile pe stdout.
                    # Păstrăm finalul fiecăruia: acolo apar de obicei eroarea și sumarul.
                    iesire = "\n".join(
                        text[-_MAX_CHARS_EROARE:] for text in (stdout, stderr) if text
                    )
                    job.rezultat = f"Comandă eșuată (cod de ieșire {cod}).\n{iesire}".strip()

        except subprocess.TimeoutExpired:
            with self._lock:
                job = self._joburi[job_id]
                job.status = StatusJob.EROARE
                job.rezultat = "Job întrerupt: a depășit limita de 10 minute."

        except Exception as e:
            with self._lock:
                job = self._joburi[job_id]
                job.status = StatusJob.EROARE
                job.rezultat = f"Eroare neașteptată: {str(e)}"

    @staticmethod
    def _omoara_grupul(proc) -> None:
        try:
            if os.name == "posix":
                os.killpg(proc.pid, signal.SIGKILL)
            else:
                proc.kill()
        except (ProcessLookupError, PermissionError, OSError):
            pass
        try:
            proc.wait(timeout=5)
        except Exception:
            pass

    def status_job(self, job_id: str) -> str:
        """Returnează statusul curent al unui job specific."""
        with self._lock:
            job = self._joburi.get(job_id)
            if job is None:
                return f"Nu există niciun job cu ID-ul '{job_id}'."
            return (
                f"Job {job.id} ({job.descriere}): {job.status.value}. "
                f"{job.rezultat if job.status != StatusJob.IN_DESFASURARE else ''}"
            )

    def toate_joburile(self) -> str:
        """Returnează un sumar al tuturor joburilor (active și terminate)."""
        with self._lock:
            if not self._joburi:
                return "Niciun job pornit până acum."
            linii = [
                f"[{job.id}] {job.descriere} — {job.status.value}"
                for job in self._joburi.values()
            ]
        return "\n".join(linii)

    def joburi_neanuntate(self) -> list[Job]:
        """
        Returnează joburile terminate (succes sau eroare) care încă nu au
        fost anunțate proactiv. Le marchează ca anunțate înainte de a le
        returna, ca să nu fie anunțate de două ori.
        """
        with self._lock:
            neanuntate = [
                job for job in self._joburi.values()
                if job.status != StatusJob.IN_DESFASURARE and not job.anuntat
            ]
            for job in neanuntate:
                job.anuntat = True

        return neanuntate


# Instanță globală unică, folosită de unelte și de main.py
manager_joburi = JobManager()


def porneste_thread_watcher(interval_secunde: float = 2.0, la_job_terminat=None):
    """
    Pornește thread-ul care verifică periodic joburile terminate și le
    afișează proactiv în terminal. Apelat o singură dată din main.py,
    la pornirea programului.
    """
    def bucla_watcher():
        while True:
            time.sleep(interval_secunde)
            joburi_noi = manager_joburi.joburi_neanuntate()

            for job in joburi_noi:
                simbol = "✅" if job.status == StatusJob.TERMINAT else "❌"
                print(
                    f"\n{simbol} [Job în fundal terminat] {job.descriere} "
                    f"({job.status.value}): {job.rezultat}\nTu: ",
                    end="",
                    flush=True,
                )
                if la_job_terminat is not None:
                    try:
                        la_job_terminat(job)
                    except Exception as e:
                        print(f"[Joburi] Callback-ul de anunț a eșuat: {e}")

    thread = threading.Thread(target=bucla_watcher, daemon=True)
    thread.start()
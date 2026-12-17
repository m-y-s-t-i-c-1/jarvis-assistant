"""Un job eșuat trebuie să păstreze mesajul de eroare, și când comanda îl scrie pe stdout."""

import sys

from src.core.jobs import Job, JobManager, StatusJob


def _ruleaza(cod: str) -> Job:
    manager = JobManager()
    manager._joburi["j"] = Job(id="j", descriere="test")
    manager._ruleaza_in_fundal("j", [sys.executable, "-c", cod], ".")
    return manager._joburi["j"]


def test_eroarea_de_pe_stdout_nu_se_pierde():
    job = _ruleaza("import sys; print('FAILED test_x - assert 1 == 2'); sys.exit(1)")
    assert job.status == StatusJob.EROARE
    assert "FAILED test_x" in job.rezultat
    assert "cod de ieșire 1" in job.rezultat


def test_stdout_si_stderr_sunt_pastrate_amandoua():
    job = _ruleaza("import sys; print('din stdout'); print('din stderr', file=sys.stderr); sys.exit(2)")
    assert "din stdout" in job.rezultat
    assert "din stderr" in job.rezultat


def test_la_output_lung_se_pastreaza_finalul():
    job = _ruleaza("import sys; print('x' * 20000); print('SUMAR FINAL'); sys.exit(1)")
    assert job.rezultat.endswith("SUMAR FINAL")
    assert len(job.rezultat) < 5000

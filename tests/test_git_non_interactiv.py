"""Uneltele git nu trebuie să ceară parole pe terminal și nu taie un push legitim la 30 s."""
import subprocess

from src.tools import developer


def _captureaza(monkeypatch):
    apeluri = []

    def fals_run(cmd, **kw):
        apeluri.append((cmd, kw))
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    monkeypatch.setattr(developer.subprocess, "run", fals_run)
    return apeluri


def test_git_ruleaza_fara_terminal(monkeypatch, tmp_path):
    apeluri = _captureaza(monkeypatch)
    developer.git_status(cale_repo=str(tmp_path))
    cmd, kw = apeluri[0]
    assert kw["stdin"] == subprocess.DEVNULL
    assert kw["env"]["GIT_TERMINAL_PROMPT"] == "0"
    assert kw["timeout"] == 30


def test_git_push_are_timeout_mai_mare(monkeypatch, tmp_path):
    apeluri = _captureaza(monkeypatch)
    developer.git_push(cale_repo=str(tmp_path))
    assert apeluri[0][1]["timeout"] == 120

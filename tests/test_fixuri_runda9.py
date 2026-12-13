"""Runda 9: valori git periculoase, acțiuni repetate la reluare, anunțul joburilor, modelul Gemini."""
import importlib
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.tools import developer

RADACINA = Path(__file__).resolve().parents[1]


def _git(cale, *args):
    return subprocess.run(
        ["git", "-c", "user.email=t@t", "-c", "user.name=t", *args],
        cwd=cale, check=True, capture_output=True, text=True,
    ).stdout.strip()


@pytest.fixture
def repo(tmp_path):
    _git(tmp_path, "init", "-q", "-b", "main")
    (tmp_path / "f.txt").write_text("unu\n")
    _git(tmp_path, "add", "f.txt")
    _git(tmp_path, "commit", "-qm", "unu")
    return tmp_path


@pytest.mark.parametrize("branch", ["+main", ":main", "main:alt", "."])
def test_git_push_respinge_refspec_periculos(repo, branch):
    with pytest.raises(ValueError):
        developer.git_push(branch=branch, cale_repo=str(repo))


@pytest.mark.parametrize("remote", ["https://example.com/x.git", "../alt", "git@host:x.git"])
def test_git_push_accepta_doar_nume_de_remote(repo, remote):
    with pytest.raises(ValueError):
        developer.git_push(remote=remote, cale_repo=str(repo))


@pytest.mark.parametrize("valoare", [".", "f.txt"])
def test_git_checkout_nu_arunca_modificarile(repo, valoare):
    (repo / "f.txt").write_text("munca necomisa\n")
    try:
        developer.git_checkout(valoare, cale_repo=str(repo))
    except ValueError:
        pass
    assert (repo / "f.txt").read_text() == "munca necomisa\n"


def test_git_checkout_de_branch_merge_in_continuare(repo):
    developer.git_checkout("fix/nou", creeaza_nou="da", cale_repo=str(repo))
    developer.git_checkout("main", cale_repo=str(repo))
    assert _git(repo, "branch", "--show-current") == "main"
    developer.git_checkout("fix/nou", cale_repo=str(repo))
    assert _git(repo, "branch", "--show-current") == "fix/nou"


def _tura(raspuns):
    parte = SimpleNamespace(text=None, function_response=SimpleNamespace(response=raspuns))
    return [
        SimpleNamespace(role="user", parts=[SimpleNamespace(text="fă", function_response=None)]),
        SimpleNamespace(role="user", parts=[parte]),
    ]


def test_unealta_rulata_in_tura_curenta_e_recunoscuta():
    from src.core.agent import _unealta_deja_rulata

    assert _unealta_deja_rulata(_tura({"rezultat": "ok"}))
    assert not _unealta_deja_rulata(_tura({"eroare": "refuzat"}))
    nou = SimpleNamespace(role="user", parts=[SimpleNamespace(text="altceva", function_response=None)])
    assert not _unealta_deja_rulata(_tura({"rezultat": "ok"}) + [nou])


def test_modelul_gemini_nu_mai_e_scris_direct_in_cod():
    gasite = [
        str(f.relative_to(RADACINA))
        for f in [RADACINA / "main.py", *(RADACINA / "src").rglob("*.py")]
        if f.name != "config.py" and '"gemini-3' in f.read_text(encoding="utf-8")
    ]
    assert gasite == []


def test_reluarea_vocala_nu_sterge_unealta_deja_executata(monkeypatch):
    # Modulele audio/ML sunt înlocuite doar pe durata testului, ca să ruleze și în CI.
    inainte = set(sys.modules)
    for nume in ("sounddevice", "torch", "scipy", "scipy.signal", "scipy.io", "scipy.io.wavfile",
                 "faster_whisper", "chromadb", "chromadb.utils"):
        monkeypatch.setitem(sys.modules, nume, MagicMock())
    try:
        audio_loop = importlib.import_module("src.core.audio_loop")
        _verifica_reluarea(audio_loop, monkeypatch)
    finally:
        for nume in set(sys.modules) - inainte:
            if nume.startswith("src.core."):
                sys.modules.pop(nume)
                if hasattr(sys.modules["src.core"], nume.rsplit(".", 1)[1]):
                    delattr(sys.modules["src.core"], nume.rsplit(".", 1)[1])


def _verifica_reluarea(audio_loop, monkeypatch):

    class Limita(Exception):
        code = 429

    vazut = []

    def fals_agent(client, model, prompt, istoric, **kw):
        vazut.append(len(istoric))
        if len(vazut) == 1:
            istoric.append(SimpleNamespace(parts=[SimpleNamespace(function_response=None)]))
            istoric.append(SimpleNamespace(parts=[SimpleNamespace(function_response=object())]))
            raise Limita()
        return "gata"

    monkeypatch.setattr(audio_loop, "agent_loop_streaming", fals_agent)
    monkeypatch.setattr(audio_loop.time, "sleep", lambda s: None)
    istoric = [SimpleNamespace(parts=[])]
    audio_loop._agent_streaming_cu_fallback_chei(iter([1, 2, 3]), "m", "p", istoric, 0, lambda s: None, None)
    assert vazut == [1, 3]

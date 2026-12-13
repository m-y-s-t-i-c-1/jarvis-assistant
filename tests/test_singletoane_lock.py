"""Modelele grele (VAD, Whisper, wake word) se încarcă o singură dată, chiar și din thread-uri concurente."""
import importlib
import sys
import threading
import time
import types

import pytest


def _apeleaza_concurent(functie, n=8):
    rezultate = []
    bariera = threading.Barrier(n)

    def rul():
        bariera.wait()
        rezultate.append(functie())

    fire = [threading.Thread(target=rul) for _ in range(n)]
    for f in fire:
        f.start()
    for f in fire:
        f.join()
    return rezultate


def test_stt_incarca_modelul_o_singura_data(monkeypatch):
    modul_fals = types.ModuleType("faster_whisper")
    incarcari = []

    class WhisperFals:
        def __init__(self, *a, **k):
            incarcari.append(1)
            time.sleep(0.05)  # fereastră în care un al doilea thread ar încărca din nou

    modul_fals.WhisperModel = WhisperFals
    monkeypatch.setitem(sys.modules, "faster_whisper", modul_fals)
    try:
        stt = importlib.import_module("src.core.stt")
    except Exception as e:
        pytest.skip(f"stt nu se poate importa aici: {e}")
    # Dacă modulul era deja importat (cu alt WhisperModel), îl înlocuim explicit pe cel din modul.
    monkeypatch.setattr(stt, "WhisperModel", WhisperFals)
    monkeypatch.setattr(stt, "_model", None)
    rezultate = _apeleaza_concurent(stt._obtine_model)
    assert len(incarcari) == 1
    assert all(r is rezultate[0] for r in rezultate)

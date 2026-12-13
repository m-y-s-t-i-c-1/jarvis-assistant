"""Contorul de ture din server.py nu pierde incrementări la apeluri concurente."""
import sys
import threading
import types

import pytest


def test_contor_ture_ui_concurent(monkeypatch):
    try:
        from src.ui import server
    except Exception as e:
        pytest.skip(f"server.py nu se poate importa aici: {e}")

    consolidari = []
    modul_fals = types.ModuleType("src.core.consolidare")
    modul_fals.consolidare = types.SimpleNamespace(ruleaza=lambda **k: consolidari.append(1))
    monkeypatch.setitem(sys.modules, "src.core.consolidare", modul_fals)
    monkeypatch.setattr(server.memorie, "extrage_si_salveaza", lambda *a, **k: None)
    monkeypatch.setattr(server, "_gemini_rotatie", iter(lambda: object(), None))
    monkeypatch.setattr(server, "_ture_ui", 0)

    n = server.CONSOLIDARE_LA_N_TURE_UI * 40
    fire = [threading.Thread(target=server._memorie_in_fundal, args=("u", "r")) for _ in range(n)]
    # Comutări foarte dese între thread-uri, ca o incrementare neprotejată să piardă valori.
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        for f in fire:
            f.start()
        for f in fire:
            f.join()
    finally:
        sys.setswitchinterval(interval)

    assert server._ture_ui == n

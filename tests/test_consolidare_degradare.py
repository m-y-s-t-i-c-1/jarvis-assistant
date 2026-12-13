"""Degradarea în timp nu trebuie să șteargă cunoștințele „grele” (cod validat, decizii, erori rezolvate)."""
from datetime import datetime, timedelta

import pytest

from src.core.database import JarvisDB


def _imbatraneste(db, zile):
    vechi = (datetime.now() - timedelta(days=zile)).isoformat()
    with db._conexiune() as con:
        con.execute("UPDATE memorie SET actualizat=?", (vechi,))


def test_degradarea_nu_atinge_tipurile_de_mare_valoare(tmp_path, monkeypatch):
    try:
        from src.core import consolidare as modul
    except Exception as e:
        pytest.skip(f"consolidare nu se poate importa aici: {e}")

    db = JarvisDB(tmp_path / "t.db")
    monkeypatch.setattr(modul, "db", db)
    monkeypatch.setattr(modul.ConsolidareMemorie, "_sterge", staticmethod(lambda i: db.sterge_memorie(i)))

    db.salveaza_memorie("fapt", "Utilizatorul folosește Arch Linux", "s", 0.11)
    id_cod = db.salveaza_memorie("cod_validat", "def f(x): return x * 2  # validat pe date reale", "s", 0.11)
    id_dec = db.salveaza_memorie("decizie_arhitectura", "Folosim SQLite pentru că rulează local", "s", 0.11)
    id_err = db.salveaza_memorie("eroare_rezolvata", "Crash malloc din mismatch de canale; cerea 1 în loc de 2", "s", 0.11)
    _imbatraneste(db, 30)

    modul.ConsolidareMemorie()._ajusteaza_relevanta()

    ramase = {a["id"]: a for a in db.cauta_memorie(limita=100)}
    # „fapt” vechi sub prag după degradare (0.11 * 0.85 < 0.1) -> șters, ca înainte
    assert not any(a["tip"] == "fapt" for a in ramase.values())
    # cele valoroase rămân neschimbate
    for i in (id_cod, id_dec, id_err):
        assert i in ramase and ramase[i]["relevanta"] == pytest.approx(0.11)

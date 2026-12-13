"""Memoria: deduplicare sigură la scrieri concurente și indexare în RAG la salvare."""
import sys
import threading
import types

from src.core.database import JarvisDB


def test_salveaza_memorie_concurent_nu_dubleaza(tmp_path):
    db = JarvisDB(tmp_path / "t.db")
    bariera = threading.Barrier(12)

    def rul():
        bariera.wait()
        db.salveaza_memorie("fapt", "Utilizatorul folosește Arch Linux", "s1")

    fire = [threading.Thread(target=rul) for _ in range(12)]
    for f in fire:
        f.start()
    for f in fire:
        f.join()
    assert len(db.cauta_memorie(limita=100)) == 1


def test_extragere_indexeaza_amintirea_in_rag(tmp_path, monkeypatch):
    from src.core import memory

    db = JarvisDB(tmp_path / "t.db")
    monkeypatch.setattr(memory, "db", db)

    indexate = []
    rag_fals = types.ModuleType("src.core.rag")
    rag_fals.rag = types.SimpleNamespace(
        indexeaza_amintire=lambda tip, continut, sursa="", amintire_id=0: indexate.append((tip, continut, amintire_id)) or "x"
    )
    monkeypatch.setitem(sys.modules, "src.core.rag", rag_fals)

    class Models:
        def generate_content(self, **k):
            return types.SimpleNamespace(text='{"fapte": ["Utilizatorul lucrează la proiectul Jarvis"]}')

    client = types.SimpleNamespace(models=Models())
    assert memory.memorie.extrage_si_salveaza("salut", "salut", "s1", client) == 1
    assert len(indexate) == 1
    tip, continut, amintire_id = indexate[0]
    assert tip == "fapt" and "Jarvis" in continut and amintire_id == db.cauta_memorie()[0]["id"]

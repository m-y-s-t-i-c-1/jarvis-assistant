import threading

from src.core.rotatie import RotatieSigura


def test_rotatie_ciclica_si_len():
    r = RotatieSigura(["a", "b", "c"])
    assert len(r) == 3
    assert [next(r) for _ in range(7)] == ["a", "b", "c", "a", "b", "c", "a"]


def test_rotatie_distribuie_egal_intre_thread_uri():
    r = RotatieSigura(range(4))
    colectate = []
    lock = threading.Lock()

    def rul():
        local = [next(r) for _ in range(1000)]
        with lock:
            colectate.extend(local)

    fire = [threading.Thread(target=rul) for _ in range(8)]
    for f in fire:
        f.start()
    for f in fire:
        f.join()
    assert len(colectate) == 8000
    assert all(colectate.count(i) == 2000 for i in range(4))

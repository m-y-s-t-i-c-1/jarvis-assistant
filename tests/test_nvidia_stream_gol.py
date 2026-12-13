"""Un stream NVIDIA gol nu e succes: cascada trebuie să treacă la următoarea combinație."""
from src.core import llm_provider as lp


def test_stream_gol_trece_la_urmatoarea_combinatie(monkeypatch):
    pool = [
        {"cheie": "k1", "model": "m1", "params": {}},
        {"cheie": "k2", "model": "m2", "params": {}},
    ]
    monkeypatch.setattr(lp, "_pool_conversatie", pool)
    monkeypatch.setattr(lp, "_nvidia_rotatie_conversatie", lp.RotatieSigura(pool))
    monkeypatch.setattr(lp, "_modele_nvidia_retrase", set())

    apeluri = []

    def fals_apel(base_url, cheie, model, mesaje, **k):
        apeluri.append(model)
        return iter([]) if model == "m1" else iter([b'data: {"choices":[{"delta":{"content":"salut"}}]}', b"data: [DONE]"])

    monkeypatch.setattr(lp, "_apel_chat_openai", fals_apel)
    assert lp.intreaba_nvidia_conversatie([{"role": "user", "content": "x"}], stream=True) == "salut"
    assert apeluri == ["m1", "m2"]

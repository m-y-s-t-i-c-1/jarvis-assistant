"""Runda 10: clasificarea erorilor temporare, rotația cheilor, istoric după fallback."""
import os

import pytest
from google.genai import types

os.environ.setdefault("GEMINI_API_KEY", "test-key")


@pytest.fixture
def main_mod(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", os.environ.get("GEMINI_API_KEY", "test-key"))
    import main
    return main


class _Eroare(Exception):
    def __init__(self, mesaj, code=None):
        super().__init__(mesaj)
        self.code = code


@pytest.mark.parametrize("eroare, asteptat", [
    (_Eroare("503 UNAVAILABLE. overloaded"), True),
    (_Eroare("x", code=429), True),
    (_Eroare("max_tokens limit 500 exceeded", code=400), False),   # cod numeric = decizie finală
    (_Eroare("limit 500 tokens"), False),                          # număr izolat în mesaj
    (_Eroare("API key not valid", code=400), True),                # excepția: cheie invalidă
    (_Eroare("API_KEY_INVALID"), True),
    (_Eroare("RESOURCE_EXHAUSTED"), True),
    (_Eroare("HTTP status 502 bad gateway"), True),
    (_Eroare("id 4290 foo"), False),
    (_Eroare("not found", code=404), False),
])
def test_este_eroare_temporara(main_mod, eroare, asteptat):
    assert main_mod._este_eroare_temporara(eroare) is asteptat


def test_gemini_incearca_fiecare_client_o_singura_data(main_mod, monkeypatch):
    clienti = ["c1", "c2", "c3"]
    monkeypatch.setattr(main_mod, "_gemini_clienti", clienti)
    folositi = []

    def fals_agent(client, *a, **k):
        folositi.append(client)
        raise _Eroare("503 UNAVAILABLE")

    monkeypatch.setattr(main_mod, "agent_loop", fals_agent)
    monkeypatch.setattr(main_mod, "urmatorul_client", lambda: "c2")
    monkeypatch.setattr(main_mod, "groq_client", None)
    monkeypatch.setattr(main_mod, "ruleaza_cascada_externa", lambda *a, **k: "ok extern")
    monkeypatch.setattr(main_mod.time, "sleep", lambda s: None)

    assert main_mod._ruleaza_gemini_apoi_restul([], "sp") == "ok extern"
    assert folositi == ["c2", "c3", "c1"]


def test_raspuns_adaugat_dupa_model_fara_text(main_mod):
    istoric = [
        types.Content(role="user", parts=[types.Part(text="fă ceva")]),
        types.Content(role="model", parts=[types.Part(
            function_call=types.FunctionCall(name="x", args={}))]),
    ]
    main_mod._asigura_raspuns_in_istoric(istoric, "Răspuns Groq")
    assert istoric[-1].parts[0].text == "Răspuns Groq"


def test_raspuns_model_cu_text_nu_se_dubleaza(main_mod):
    istoric = [
        types.Content(role="user", parts=[types.Part(text="salut")]),
        types.Content(role="model", parts=[types.Part(text="salut!")]),
    ]
    main_mod._asigura_raspuns_in_istoric(istoric, "alt text")
    assert len(istoric) == 2
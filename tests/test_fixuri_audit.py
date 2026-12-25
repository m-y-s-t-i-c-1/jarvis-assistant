"""Teste de regresie pentru bugurile din audit (#3, #4, #5, #6, #28)."""
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from src.core.avarie import RaspunsAvarie


def test_agent_streaming_ignora_partile_thought():
    """#3: agent_loop_streaming nu trimite părțile cu thought=True la TTS sau în text_complet."""
    from src.core.agent import agent_loop_streaming

    chunk = SimpleNamespace(
        candidates=[
            SimpleNamespace(
                content=SimpleNamespace(
                    parts=[
                        SimpleNamespace(text="Gând intern secret.", function_call=None, thought=True),
                        SimpleNamespace(text="Răspuns real.", function_call=None, thought=False),
                    ]
                )
            )
        ]
    )
    client = MagicMock()
    client.chats.create.return_value.send_message_stream.return_value = [chunk]

    rostite = []
    istoric = [SimpleNamespace(role="user", parts=[SimpleNamespace(text="salut", function_call=None)])]
    rezultat = agent_loop_streaming(client, "gemini-test", "sys", istoric, la_propozitie_gata=rostite.append)

    assert "Gând intern" not in rezultat
    assert "Răspuns real." in rezultat
    assert all("Gând intern" not in p for p in rostite)


def test_asigura_raspuns_in_istoric_ignora_avarie(monkeypatch):
    """#4: RaspunsAvarie nu trebuie adăugat ca tură model în istoric."""
    import sys
    import types as _t
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    monkeypatch.setitem(sys.modules, "groq", _t.SimpleNamespace(Groq=lambda **k: None))
    import main as main_mod

    istoric = [SimpleNamespace(role="user", parts=[SimpleNamespace(text="salut")])]
    main_mod._asigura_raspuns_in_istoric(istoric, RaspunsAvarie("Eroare temporară"))
    assert len(istoric) == 1
    assert istoric[-1].role == "user"

    main_mod._asigura_raspuns_in_istoric(istoric, "Răspuns valid")
    assert len(istoric) == 2
    assert istoric[-1].role == "model"


def test_parts_none_nu_arunca_typeerror():
    """#5: Content cu parts=None nu crapă în _istoric_la_mesaje_openai și _mesaje_la_text."""
    from src.core.llm_provider import _istoric_la_mesaje_openai
    from src.core.context_manager import _mesaje_la_text

    istoric = [
        SimpleNamespace(role="user", parts=None),
        SimpleNamespace(role="model", parts=[SimpleNamespace(text="bună")]),
    ]
    mesaje = _istoric_la_mesaje_openai(istoric, "sys")
    assert mesaje == [
        {"role": "system", "content": "sys"},
        {"role": "assistant", "content": "bună"},
    ]

    text = _mesaje_la_text(istoric)
    assert "bună" in text


def test_consolidare_protejeaza_id_pastrat_si_tipuri_protejate():
    """#6: id-urile al căror text apare în consolidate și TIPURI_FARA_DEGRADARE nu sunt șterse."""
    from src.core.consolidare import ConsolidareMemorie

    existente = [
        {"id": 1, "tip": "fapt", "continut": "Text păstrat exact", "relevanta": 0.8},
        {"id": 2, "tip": "eroare_rezolvata", "continut": "Soluție importantă", "relevanta": 1.0},
        {"id": 3, "tip": "fapt", "continut": "Text redundant de șters", "relevanta": 0.5},
    ]
    sterse = []
    date_ai = {
        "consolidate": [{"tip": "fapt", "continut": "Text păstrat exact", "relevanta": 0.9}],
        "de_sters": [1, 2, 3],
        "_ids_prompt": {1, 2, 3},
        "observatii": "test",
    }

    c = ConsolidareMemorie()
    with (
        patch.object(c, "_deduplicare_rapida", return_value=0),
        patch.object(c, "_ajusteaza_relevanta", return_value=0),
        patch.object(c, "_consolidare_cu_ai", return_value=date_ai),
        patch.object(c, "_sterge", side_effect=sterse.append),
        patch("src.core.consolidare.db") as mock_db,
        patch("src.core.consolidare.rag") as mock_rag,
    ):
        mock_db.cauta_memorie.return_value = existente
        mock_rag.statistici.return_value = {}
        c._ruleaza_ciclu(client=MagicMock(), model="gemini-test")

    assert sterse == [3]


@pytest.mark.parametrize("tip_invalid", ["mijloc", "triple", "abc", ""])
def test_click_la_pozitie_respinge_tip_invalid(tip_invalid):
    """#28: click_la_pozitie returnează eroare la tip invalid și nu execută click stânga."""
    from src.tools import control_ecran

    with patch.object(control_ecran, "_cere_pyautogui") as mock_gui:
        rez = control_ecran.click_la_pozitie(10, 20, tip=tip_invalid)

    assert "Eroare" in rez
    mock_gui.assert_not_called()


def test_confirma_prin_ws_revine_repede_cand_nu_mai_sunt_clienti(monkeypatch):
    """#2: _confirma_prin_ws nu așteaptă 60s dacă conexiuni_active devine gol."""
    import asyncio
    import time
    from src.ui import server

    monkeypatch.setattr(server, "_loop_principal", object())
    monkeypatch.setattr(server, "conexiuni_active", {object()})
    monkeypatch.setattr(server, "TIMEOUT_CONFIRMARE", 60)

    def _fake_run_coro(coro, loop):
        coro.close()
        server.conexiuni_active.clear()
        fut = MagicMock()
        fut.result.return_value = None
        return fut

    monkeypatch.setattr(asyncio, "run_coroutine_threadsafe", _fake_run_coro)

    t0 = time.monotonic()
    rez = server._confirma_prin_ws("git_push", {"branch": "main"})
    durata = time.monotonic() - t0

    assert rez is False
    assert durata < 3.0


def test_calendar_google_cai_absolute_independente_de_cwd(monkeypatch, tmp_path):
    """#4: _CALE_CREDENTIALS și _CALE_TOKEN nu depind de directorul curent."""
    from pathlib import Path
    from src.tools import calendar_google

    monkeypatch.chdir(tmp_path)
    radacina = Path(calendar_google.__file__).resolve().parents[2]
    assert Path(calendar_google._CALE_CREDENTIALS) == radacina / "credentials.json"
    assert Path(calendar_google._CALE_TOKEN) == radacina / "token.json"
    assert Path(calendar_google._CALE_CREDENTIALS).is_absolute()
    assert Path(calendar_google._CALE_TOKEN).is_absolute()


def test_confirmare_vocala_are_pauza_ecou_dupa_tts(monkeypatch):
    """#6: cere_confirmare_vocala așteaptă 0.3s după spune() înainte de ascultare."""
    import sys
    import time
    import types as _t
    from src.core import confirmare_vocala

    ordine = []
    fake_detector = MagicMock()
    fake_detector.asculta_pana_la_pauza.side_effect = lambda: (ordine.append("asculta"), b"audio")[1]

    monkeypatch.setitem(sys.modules, "src.core.tts", _t.SimpleNamespace(spune=lambda msg: ordine.append("spune")))
    monkeypatch.setitem(sys.modules, "src.core.vad", _t.SimpleNamespace(obtine_detector=lambda: fake_detector))
    monkeypatch.setitem(sys.modules, "src.core.stt", _t.SimpleNamespace(transcrie=lambda audio: "da"))
    monkeypatch.setattr(time, "sleep", lambda sec: ordine.append(("sleep", sec)))

    rez = confirmare_vocala.cere_confirmare_vocala("git_commit", {"mesaj": "test"})
    assert rez is True
    assert ordine[:3] == ["spune", ("sleep", 0.3), "asculta"]


def test_salveaza_memorie_deduplica_diacritice_romanesti(tmp_path):
    """#7: Școală și școală sunt tratate ca duplicate la salveaza_memorie."""
    from src.core.database import JarvisDB

    db_test = JarvisDB(tmp_path / "test.db")
    id1 = db_test.salveaza_memorie("fapt", "Școală de vară", sursa="t1", relevanta=0.7)
    id2 = db_test.salveaza_memorie("fapt", "școală de vară", sursa="t2", relevanta=0.9)

    assert id1 == id2
    amintiri = db_test.cauta_memorie(tip="fapt")
    assert len(amintiri) == 1
    assert amintiri[0]["relevanta"] == 0.9

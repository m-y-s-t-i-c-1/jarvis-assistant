from unittest.mock import MagicMock

import pytest

from src.tools import calendar_google


@pytest.fixture
def calendar_gol(monkeypatch):
    service = MagicMock()
    service.events.return_value.list.return_value.execute.return_value = {"items": []}
    monkeypatch.setattr(calendar_google, "_obtine_service", lambda: service)


@pytest.mark.parametrize("zi, asteptat", [
    ("azi", "Nu mai ai niciun eveniment azi."),
    ("astăzi", "Nu mai ai niciun eveniment azi."),
    ("2030-03-05", "Nu ai niciun eveniment pe 05.03.2030."),
    ("", "Nu ai niciun eveniment viitor în calendar."),
])
def test_mesaj_zi_libera(calendar_gol, zi, asteptat):
    assert calendar_google.evenimente_viitoare(zi=zi) == asteptat

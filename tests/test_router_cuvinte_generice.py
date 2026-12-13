import pytest

from src.core.router import clasifica


@pytest.mark.parametrize("text", [
    "explică-mi un proces de învățare", "ce job mi se potrivește", "ce înseamnă protocolul IP",
    "cum se caută într-o listă în python", "ce este memoria cache", "ce face un push într-o stivă",
])
def test_cuvintele_generice_nu_trimit_pe_unelte(text):
    assert clasifica(text) != "unelte"


@pytest.mark.parametrize("text", [
    "caută restaurante în Iași", "Jarvis, caută știri", "fă push", "care e IP-ul meu",
    "ce joburi rulează", "câtă memorie folosesc", "poți să cauți prețul",
])
def test_cererile_reale_raman_pe_unelte(text):
    assert clasifica(text) == "unelte"

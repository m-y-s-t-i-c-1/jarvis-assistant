"""Pattern-uri adăugate în blacklist: blochează comenzile distructive, dar nu textul legitim."""
import pytest

from src.core.security import verifica_blacklist


@pytest.mark.parametrize("text", [
    "kill -9 -1",
    "pkill -9 Xorg",
    "killall firefox",
    "truncate -s 0 ~/.bashrc",
    "echo x > ~/.bashrc",
    "echo 'alias a=b' >> $HOME/.zshrc",
    "echo x > /home/vasea/.ssh/authorized_keys",
    "echo x > /etc/hosts",
    "systemctl stop sshd",
    "systemctl disable NetworkManager",
    "mv ~/docs /dev/null",
])
def test_scrie_text_distructiv_e_blocat(text):
    ok, _ = verifica_blacklist("scrie_text", {"text": text})
    assert not ok, text


@pytest.mark.parametrize("text", [
    "kill 1234",
    "kill -9 4321",
    "echo salut > rezultat.txt",
    "ls > /tmp/lista.txt",
    "systemctl status sshd",
    "systemctl --user stop mpd",
    "mv fisier.txt /tmp/arhiva/",
    "cat ~/.bashrc",
    "ce înseamnă truncated în engleză",
    "sunt pe skill-ul killer",
])
def test_scrie_text_legitim_nu_e_blocat(text):
    ok, motiv = verifica_blacklist("scrie_text", {"text": text})
    assert ok, f"{text!r} blocat fals: {motiv}"

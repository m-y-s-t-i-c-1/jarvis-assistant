"""
Marcaj pentru mesajele de avarie (răspuns gol, provideri indisponibili etc.).

Se afișează utilizatorului ca orice text, dar tura NU se salvează în DB/RAG și nu
ajunge la extragerea de amintiri (ar putea produce amintiri false).
"""


class RaspunsAvarie(str):
    pass

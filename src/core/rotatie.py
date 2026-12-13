"""Iterator ciclic thread-safe, folosit pentru rotația cheilor/clienților/combinațiilor de modele."""

import itertools
import threading


class RotatieSigura:
    """
    Iterator ciclic peste `elemente`, sigur la acces concurent (next() din mai multe thread-uri).
    Are `__len__` (câte elemente sunt), ca apelanții să știe câte încercări să facă înainte să renunțe.
    """

    def __init__(self, elemente):
        elemente = list(elemente)
        self._n = len(elemente)
        self._ciclu = itertools.cycle(elemente)
        self._lock = threading.Lock()

    def __len__(self):
        return self._n

    def __iter__(self):
        return self

    def __next__(self):
        with self._lock:
            return next(self._ciclu)

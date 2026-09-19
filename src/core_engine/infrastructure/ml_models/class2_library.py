from __future__ import annotations

from typing import Any

from core_engine.application.ports.model import MolecularModelPort
from core_engine.domain.models.spectrum import MSSpectrum


class Class2LibraryStrategy(MolecularModelPort):
    """CASMI Class 2 retrieval against large public in-silico libraries.

    The library index (MatchMS-format spectral library) is a deliberate
    integration target for a later sprint. The contract is finalized now so
    callers and tests already depend on its interface.
    """

    name = "class2-library"

    def __init__(self, index_path: str | None = None, library: Any = None) -> None:
        self._index_path = index_path
        self._library = library

    def predict(self, spectrum: MSSpectrum, top_k: int):
        raise NotImplementedError(
            "Class2 library retrieval requires an in-silico index; wire it in sprint E7."
        )

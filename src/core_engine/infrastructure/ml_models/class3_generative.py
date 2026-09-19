from __future__ import annotations

from typing import Any

from core_engine.application.ports.model import MolecularModelPort
from core_engine.domain.models.spectrum import MSSpectrum


class Class3GenerativeStrategy(MolecularModelPort):
    """CASMI Class 3 generative / learned molecular identification.

    Trained neural checkpoints are pluggable via configuration. The interface
    is versioned now; the concrete regressor is a sprint E7 deliverable.
    """

    name = "class3-generative"

    def __init__(self, checkpoint_path: str | None = None, model: Any = None) -> None:
        self._checkpoint_path = checkpoint_path
        self._model = model

    def predict(self, spectrum: MSSpectrum, top_k: int):
        raise NotImplementedError(
            "Class3 generative identification requires a trained checkpoint; wire it in sprint E7."
        )

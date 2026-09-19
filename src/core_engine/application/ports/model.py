from __future__ import annotations

from abc import ABC, abstractmethod

from core_engine.domain.models.candidate import CandidateMolecule
from core_engine.domain.models.spectrum import MSSpectrum


class MolecularModelPort(ABC):
    """Port for any prediction strategy that maps a spectrum to ranked candidates."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Stable identifier used for strategy routing."""

    @abstractmethod
    def predict(self, spectrum: MSSpectrum, top_k: int) -> list[CandidateMolecule]:
        """Return up to ``top_k`` candidates ranked best-first."""


class SubmissionExporterPort(ABC):
    """Port for persisting ranked predictions to a submission artifact."""

    @abstractmethod
    def export(self, rows: list[dict], output_path: str) -> None:
        """Serialize prediction rows to the caller-chosen output format."""

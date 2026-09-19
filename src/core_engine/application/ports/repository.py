from __future__ import annotations

from abc import ABC, abstractmethod

from core_engine.domain.models.candidate import CandidateMolecule
from core_engine.domain.models.spectrum import MSSpectrum


class SpectrumNotFoundError(Exception):
    """Raised when a requested spectrum cannot be located."""


class SpectrumRepositoryPort(ABC):
    """Repository port for reading experimental MS/MS spectra."""

    @abstractmethod
    def get_by_id(self, spectrum_id: str) -> MSSpectrum:
        """Fetch a single spectrum by identity."""

    @abstractmethod
    def list_all(self) -> list[MSSpectrum]:
        """List every known spectrum."""


class CandidateNotFoundError(Exception):
    """Raised when a requested candidate cannot be located."""


class CandidateRepositoryPort(ABC):
    """Repository port for querying the candidate molecule library."""

    @abstractmethod
    def search_by_precursor_mz(
        self,
        precursor_mz: float,
        adduct,
        tolerance_ppm: float,
    ) -> list[CandidateMolecule]:
        """Return candidates compatible with an observed precursor m/z."""

    @abstractmethod
    def list_all(self, limit: int | None = None) -> list[CandidateMolecule]:
        """List candidate molecules up to an optional cap."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from core_engine.domain.models.adduct import Adduct, get_adduct


@dataclass(frozen=True)
class Peak:
    """A single mass spectral peak as an immutable (m/z, intensity) pair."""

    mz: float
    intensity: float


@dataclass
class MSSpectrum:
    """Entity representing a tandem mass spectrum with experimental precursor."""

    spectrum_id: str
    precursor_mz: float
    peaks: tuple[Peak, ...]
    adduct: Adduct = field(default_factory=lambda: get_adduct("[M+H]+"))
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def base_peak(self) -> Peak:
        """Return the most intense peak of the spectrum."""
        return max(self.peaks, key=lambda peak: peak.intensity)

    @property
    def precursor_neutral_mass(self) -> float:
        """Neutral monoisotopic mass implied by precursor and adduct."""
        return self.adduct.neutral_mass_from_precursor(self.precursor_mz)

    @property
    def total_intensity(self) -> float:
        """Sum of all peak intensities."""
        return sum(peak.intensity for peak in self.peaks)

    def normalized_peaks(self) -> tuple[Peak, ...]:
        """Return peaks with intensities scaled to a maximum of 1.0."""
        base = self.base_peak.intensity
        if base <= 0:
            return self.peaks
        return tuple(Peak(peak.mz, peak.intensity / base) for peak in self.peaks)

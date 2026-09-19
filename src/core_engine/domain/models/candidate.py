from __future__ import annotations

from dataclasses import dataclass

from core_engine.domain.models.adduct import Adduct


@dataclass(frozen=True)
class CandidateMolecule:
    """Value object describing a molecular hypothesis ranked by the engine."""

    canonical_smiles: str
    formula: str
    exact_mass: float
    name: str | None = None
    inchikey: str | None = None
    source: str = "unknown"
    score: float = 0.0

    def predicted_precursor_mz(self, adduct: Adduct) -> float:
        """Expected precursor m/z of the neutral candidate for a given adduct."""
        return adduct.precursor_mz_from_neutral(self.exact_mass)

    def mass_error_ppm(self, precursor_mz: float, adduct: Adduct) -> float:
        """Absolute mass error in parts-per-million relative to the precursor."""
        expected = self.predicted_precursor_mz(adduct)
        if expected == 0:
            return float("inf")
        return abs(precursor_mz - expected) / expected * 1e6

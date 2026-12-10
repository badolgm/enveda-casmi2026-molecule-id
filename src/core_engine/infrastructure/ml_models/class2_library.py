"""CASMI Class 2 strategy: MS/MS -> predicted Morgan fingerprint -> Tanimoto retrieval.

The engine predicts a 2048-bit radius-2 Morgan (ECFP) fingerprint from the fragment
peaks and retrieves reference candidate molecules by Tanimoto chemical similarity,
gated by a precursor m/z tolerance window.

Fingerprint prediction comes from two pluggable sources:

1. ``spectral_model`` (preferred): a spectral-similarity strategy (e.g. the Class 1
   engine) retrieves the top spectral neighbours, whose real RDKit fingerprints are
   aggregated by per-bit voting. Bits endorsed by at least ``min_bit_coverage`` of
   the neighbours survive; this turns structure-aware library evidence into a
   *predicted* fingerprint.
2. Fallback (no reference configured): a deterministic ``peak-hash`` featurization
   spreads fragment m/z values onto fixed-width bit bins via double hashing, so the
   strategy remains standalone and testable.

Scoring blends the two evidence channels::

    score = tanimoto_weight * tanimoto  +  (1 - tanimoto_weight) * mass_factor

where ``tanimoto`` is the structural agreement between the predicted and candidate
fingerprints, ``mass_factor = exp(-(ppm_error / tolerance)**2)`` gates precursor
compatibility (adduct-aware), and ``tanimoto_weight`` controls the trade-off. The
additive form keeps the m/z gate meaningful even before structure evidence exists.
"""

from __future__ import annotations

import hashlib
import logging
import math

from core_engine.application.ports.model import MolecularModelPort
from core_engine.application.ports.repository import CandidateRepositoryPort
from core_engine.domain.models.candidate import CandidateMolecule
from core_engine.domain.models.spectrum import MSSpectrum
from core_engine.domain.services.candidate_ranking import rank_deduped_candidates
from core_engine.infrastructure.chemoinformatics.rdkit_adapter import (
    RDKitAdapter,
    RdkitUnavailableError,
)

LOGGER = logging.getLogger("core_engine.infrastructure.ml_models.class2_library")


class Class2LibraryStrategy(MolecularModelPort):
    """Retrieve candidate structures by predicted-fingerprint Tanimoto + m/z gate."""

    name = "class2-library"

    def __init__(
        self,
        *,
        chemoinformatics: RDKitAdapter | None = None,
        candidate_repository: CandidateRepositoryPort | None = None,
        spectral_model: MolecularModelPort | None = None,
        precursor_tolerance_ppm: float = 20.0,
        tanimoto_weight: float = 0.7,
        fingerprint_radius: int = 2,
        fingerprint_bits: int = 2048,
        min_bit_coverage: float = 0.5,
        max_spectral_neighbors: int = 8,
        candidate_limit: int | None = None,
        fingerprint_cache: dict[str, set[int]] | None = None,
        precursor_window_ppm: float | None = None,
    ) -> None:
        if not 0.0 <= tanimoto_weight <= 1.0:
            raise ValueError(f"tanimoto_weight must be in [0, 1], got {tanimoto_weight!r}.")
        self._chemoinformatics = chemoinformatics or RDKitAdapter(mol_dir="")
        self._candidate_repository = candidate_repository
        self._spectral_model = spectral_model
        self._precursor_tolerance_ppm = precursor_tolerance_ppm
        self._tanimoto_weight = tanimoto_weight
        self._fingerprint_radius = fingerprint_radius
        self._fingerprint_bits = fingerprint_bits
        self._min_bit_coverage = min_bit_coverage
        self._max_spectral_neighbors = max_spectral_neighbors
        self._candidate_limit = candidate_limit
        self._fingerprint_cache: dict[str, set[int]] = (
            fingerprint_cache if fingerprint_cache is not None else {}
        )
        self._precursor_window_ppm = precursor_window_ppm
        self._rdkit_warned = False

    def _warn_rdkit_unavailable_once(self) -> None:
        if not self._rdkit_warned:
            LOGGER.warning(
                "RDKit unavailable; Class 2 will skip fingerprint scoring (mass-only fallback)."
            )
            self._rdkit_warned = True

    # ------------------------------------------------------------------ #
    # MolecularModelPort
    # ------------------------------------------------------------------ #
    def predict(self, spectrum: MSSpectrum, top_k: int) -> list[CandidateMolecule]:
        """Rank candidates by predicted-fingerprint Tanimoto gated by m/z tolerance."""
        if self._candidate_repository is None:
            LOGGER.warning("No candidate repository wired; returning no candidates.")
            return []
        candidates = self._windowed_candidates(spectrum)
        if not candidates:
            return []

        predicted = self.predict_fingerprint(spectrum)
        scored: list[CandidateMolecule] = []
        for candidate in candidates:
            error_ppm = candidate.mass_error_ppm(spectrum.precursor_mz, spectrum.adduct)
            if self._precursor_window_ppm is not None and (
                not math.isfinite(error_ppm) or error_ppm > self._precursor_window_ppm
            ):
                continue
            try:
                candidate_bits = self._candidate_fingerprint(candidate.canonical_smiles)
                tanimoto = self._tanimoto(predicted, candidate_bits, self._fingerprint_bits)
            except RdkitUnavailableError:
                self._warn_rdkit_unavailable_once()
                tanimoto = 0.0
            mass_factor = math.exp(-((error_ppm / self._precursor_tolerance_ppm) ** 2))
            score = self._tanimoto_weight * tanimoto + (1.0 - self._tanimoto_weight) * mass_factor
            scored.append(
                CandidateMolecule(
                    canonical_smiles=candidate.canonical_smiles,
                    formula=candidate.formula,
                    exact_mass=candidate.exact_mass,
                    name=candidate.name,
                    inchikey=candidate.inchikey,
                    source=candidate.source,
                    score=round(score, 6),
                )
            )

        return rank_deduped_candidates(
            scored,
            precursor_mz=spectrum.precursor_mz,
            adduct=spectrum.adduct,
        )[:top_k]

    def _windowed_candidates(self, spectrum: MSSpectrum) -> list[CandidateMolecule]:
        """Candidate subset for scoring: precursor-window gated when enabled.

        Uses the repository's ``search_by_precursor_mz`` (e.g. a mass-sorted
        library with binary-search windows) when a window is configured and the
        repository supports it; otherwise falls back to full enumeration.
        """
        if self._precursor_window_ppm is None:
            return self._candidate_repository.list_all(limit=self._candidate_limit)
        search = getattr(self._candidate_repository, "search_by_precursor_mz", None)
        if callable(search):
            return search(spectrum.precursor_mz, spectrum.adduct, self._precursor_window_ppm)
        return self._candidate_repository.list_all(limit=self._candidate_limit)

    def _candidate_fingerprint(self, smiles: str) -> set[int]:
        """Morgan bit set for ``smiles``, memoized across queries."""
        if not smiles:
            return set()
        cached = self._fingerprint_cache.get(smiles)
        if cached is not None:
            return cached
        bits = self._chemoinformatics.morgan_bit_set(
            smiles,
            radius=self._fingerprint_radius,
            n_bits=self._fingerprint_bits,
        )
        self._fingerprint_cache[smiles] = bits
        return bits

    # ------------------------------------------------------------------ #
    # Fingerprint prediction
    # ------------------------------------------------------------------ #
    def predict_fingerprint(self, spectrum: MSSpectrum) -> set[int]:
        """Predicted on-bit set: spectral-neighbour voting, else peak-hash fallback."""
        neighbor_bits = self._spectral_neighbor_bits(spectrum)
        if neighbor_bits:
            return self._vote_bits(neighbor_bits)
        return self._peak_hash_bits(spectrum, n_bits=self._fingerprint_bits)

    def _spectral_neighbor_bits(self, spectrum: MSSpectrum) -> list[set[int]]:
        """Collect fingerprints of the top spectral neighbours (empty when unavailable)."""
        if self._spectral_model is None:
            return []
        try:
            neighbors = self._spectral_model.predict(spectrum, top_k=self._max_spectral_neighbors)
        except Exception as error:  # spectral scoring must never break fingerprint path
            LOGGER.warning("Spectral neighbour lookup failed: %s", error)
            return []
        bit_sets: list[set[int]] = []
        for neighbor in neighbors:
            try:
                bit_sets.append(
                    self._chemoinformatics.morgan_bit_set(
                        neighbor.canonical_smiles,
                        radius=self._fingerprint_radius,
                        n_bits=self._fingerprint_bits,
                    )
                )
            except RdkitUnavailableError:
                self._warn_rdkit_unavailable_once()
                continue
        return bit_sets

    def _vote_bits(self, bit_sets: list[set[int]]) -> set[int]:
        """Keep bits endorsed by enough spectral neighbours (structure consensus)."""
        threshold = math.ceil(len(bit_sets) * self._min_bit_coverage)
        if threshold < 1:
            return set()
        counts: dict[int, int] = {}
        for bits in bit_sets:
            for bit in bits:
                counts[bit] = counts.get(bit, 0) + 1
        return {bit for bit, count in counts.items() if count >= threshold}

    @staticmethod
    def _peak_hash_bits(spectrum: MSSpectrum, *, n_bits: int = 2048) -> set[int]:
        """Deterministic m/z -> bit featurization (double-hash probe spread).

        Each fragment is mapped to two independent bit positions by hashing the
        rounded ``(m/z, intensity)`` pair, giving a fixed-input-size structure
        surrogate when no in-silico reference library is configured.
        """
        bits: set[int] = set()
        for peak in spectrum.peaks:
            raw = f"{peak.mz:.4f}|{peak.intensity:.4g}"
            for probe in ("a", "b"):
                digest = hashlib.blake2b(f"{probe}|{raw}".encode("utf-8"), digest_size=4).digest()
                bits.add(int.from_bytes(digest[:4], "little") % n_bits)
        return bits

    @staticmethod
    def _tanimoto(bits_a: set[int], bits_b: set[int], n_bits: int) -> float:
        """Set-based Tanimoto over predicted and candidate bit sets."""
        if not bits_a and not bits_b:
            return 0.0
        union = len(bits_a | bits_b)
        if union == 0:
            return 0.0
        return len(bits_a & bits_b) / union

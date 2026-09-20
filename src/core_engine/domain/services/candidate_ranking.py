"""Candidate ranking with precursor-aware (near-)tie-breaking.

Ranking first sorts candidates best-first by ``score``. Candidates whose
scores are equal *or* within ``tie_threshold`` of the group maximum form a
tie group that is re-ordered by chemical fit, giving the platform a
deterministic, chemically motivated secondary ranking:

1. adduct-compatible precursors (``mass_error_ppm <= tolerance_ppm``) first;
2. ascending absolute ppm mass error;
3. ascending canonical SMILES (deterministic final tie-break).

When no usable precursor m/z (or adduct) is supplied, the chemistry-aware
secondary keys are skipped and the group is ordered by canonical SMILES only.
"""

from __future__ import annotations

import math

from core_engine.domain.models.adduct import Adduct
from core_engine.domain.models.candidate import CandidateMolecule


def rank_candidates(
    candidates: list[CandidateMolecule],
    *,
    precursor_mz: float | None = None,
    adduct: Adduct | None = None,
    tie_threshold: float = 1e-4,
    tolerance_ppm: float = 25.0,
) -> list[CandidateMolecule]:
    """Rank ``candidates`` best-first, breaking near-ties by precursor fit."""
    threshold = max(0.0, tie_threshold)
    ordered = sorted(candidates, key=lambda candidate: candidate.score, reverse=True)
    ranked: list[CandidateMolecule] = []
    start = 0
    while start < len(ordered):
        end = start + 1
        while end < len(ordered) and (ordered[start].score - ordered[end].score) <= threshold:
            end += 1
        ranked.extend(
            _sort_group(
                ordered[start:end],
                precursor_mz=precursor_mz,
                adduct=adduct,
                tolerance_ppm=tolerance_ppm,
            )
        )
        start = end
    return ranked


def _sort_group(
    group: list[CandidateMolecule],
    *,
    precursor_mz: float | None,
    adduct: Adduct | None,
    tolerance_ppm: float,
) -> list[CandidateMolecule]:
    if precursor_mz is None or precursor_mz <= 0.0 or adduct is None:
        return sorted(group, key=lambda candidate: (candidate.canonical_smiles or ""))
    decorated: list[tuple[bool, float, str, CandidateMolecule]] = []
    for candidate in group:
        error = candidate.mass_error_ppm(precursor_mz, adduct)
        ppm = error if math.isfinite(error) else float("inf")
        decorated.append(
            (ppm > max(tolerance_ppm, 0.0), ppm, candidate.canonical_smiles or "", candidate)
        )
    decorated.sort(key=lambda item: (item[0], item[1], item[2]))
    return [item[3] for item in decorated]

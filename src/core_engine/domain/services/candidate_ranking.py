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


def inchikey14(value: str | None) -> str:
    """Return the 14-char InChIKey connectivity block (or empty string)."""
    if not value:
        return ""
    text = str(value).strip()
    return text.split("-", 1)[0] if text else ""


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


def dedupe_by_inchikey14(
    candidates: list[CandidateMolecule],
    *,
    precursor_mz: float | None = None,
    adduct: Adduct | None = None,
    tolerance_ppm: float = 25.0,
) -> list[CandidateMolecule]:
    """Collapse candidates sharing an InChIKey14, preserving the best representative.

    The representative is chosen by highest score, then adduct compatibility,
    then lower absolute precursor mass error (ppm), then canonical SMILES.
    Candidates without an InChIKey14 fall back to canonical SMILES identity.
    """
    selected: dict[str, CandidateMolecule] = {}
    order: list[str] = []
    smiles_to_key: dict[str, str] = {}
    for candidate in candidates:
        ikey = inchikey14(candidate.inchikey)
        smiles = candidate.canonical_smiles or ""
        key = ikey or smiles
        if not key:
            key = f"__anon__:{len(order)}:{candidate.canonical_smiles}:{candidate.score}"
        if not ikey and smiles and smiles in smiles_to_key:
            key = smiles_to_key[smiles]
        elif ikey and smiles and smiles in smiles_to_key:
            prev_key = smiles_to_key[smiles]
            if prev_key != key and prev_key in selected:
                prev = selected.pop(prev_key)
                order = [existing for existing in order if existing != prev_key]
                if key not in selected:
                    selected[key] = prev
                    order.append(key)
                elif _is_better_candidate(
                    prev,
                    selected[key],
                    precursor_mz=precursor_mz,
                    adduct=adduct,
                    tolerance_ppm=tolerance_ppm,
                ):
                    selected[key] = prev
        if smiles:
            smiles_to_key[smiles] = key
        current = selected.get(key)
        if current is None:
            selected[key] = candidate
            order.append(key)
            continue
        if _is_better_candidate(
            candidate,
            current,
            precursor_mz=precursor_mz,
            adduct=adduct,
            tolerance_ppm=tolerance_ppm,
        ):
            selected[key] = candidate
    return [selected[key] for key in order]


def rank_deduped_candidates(
    candidates: list[CandidateMolecule],
    *,
    precursor_mz: float | None = None,
    adduct: Adduct | None = None,
    tie_threshold: float = 1e-4,
    tolerance_ppm: float = 25.0,
) -> list[CandidateMolecule]:
    """Dedupe by InChIKey14, then rank best-first with precursor-aware tie-breaks."""
    deduped = dedupe_by_inchikey14(
        candidates,
        precursor_mz=precursor_mz,
        adduct=adduct,
        tolerance_ppm=tolerance_ppm,
    )
    return rank_candidates(
        deduped,
        precursor_mz=precursor_mz,
        adduct=adduct,
        tie_threshold=tie_threshold,
        tolerance_ppm=tolerance_ppm,
    )


def _candidate_fit(
    candidate: CandidateMolecule,
    *,
    precursor_mz: float | None,
    adduct: Adduct | None,
    tolerance_ppm: float,
) -> tuple[bool, float, str]:
    if precursor_mz is None or precursor_mz <= 0.0 or adduct is None:
        return (False, float("inf"), candidate.canonical_smiles or "")
    error = candidate.mass_error_ppm(precursor_mz, adduct)
    ppm = error if math.isfinite(error) else float("inf")
    incompatible = ppm > max(tolerance_ppm, 0.0)
    return (incompatible, ppm, candidate.canonical_smiles or "")


def _is_better_candidate(
    challenger: CandidateMolecule,
    current: CandidateMolecule,
    *,
    precursor_mz: float | None,
    adduct: Adduct | None,
    tolerance_ppm: float,
) -> bool:
    if challenger.score != current.score:
        return challenger.score > current.score
    return _candidate_fit(
        challenger, precursor_mz=precursor_mz, adduct=adduct, tolerance_ppm=tolerance_ppm
    ) < _candidate_fit(
        current, precursor_mz=precursor_mz, adduct=adduct, tolerance_ppm=tolerance_ppm
    )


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
        incompatible, ppm, smiles = _candidate_fit(
            candidate, precursor_mz=precursor_mz, adduct=adduct, tolerance_ppm=tolerance_ppm
        )
        decorated.append((incompatible, ppm, smiles, candidate))
    decorated.sort(key=lambda item: (item[0], item[1], item[2]))
    return [item[3] for item in decorated]

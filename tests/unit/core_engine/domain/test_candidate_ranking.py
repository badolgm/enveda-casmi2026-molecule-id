"""Unit tests for precursor-aware candidate tie-breaking ranking."""

from __future__ import annotations

import pytest

from core_engine.domain.models.adduct import get_adduct
from core_engine.domain.models.candidate import CandidateMolecule
from core_engine.domain.services.candidate_ranking import dedupe_by_inchikey14, rank_candidates


def _candidate(smiles: str, score: float, exact_mass: float) -> CandidateMolecule:
    return CandidateMolecule(
        canonical_smiles=smiles,
        formula="",
        exact_mass=exact_mass,
        source="test",
        score=score,
    )


@pytest.fixture
def adduct():
    return get_adduct("[M+H]+")


def test_ranks_by_score_descending(adduct) -> None:
    ranked = rank_candidates(
        [_candidate("C", 0.4, 100.0), _candidate("CC", 0.9, 200.0)],
        precursor_mz=201.007,  # neutral 200 + proton
        adduct=adduct,
    )
    assert [candidate.canonical_smiles for candidate in ranked] == ["CC", "C"]


def test_equal_scores_break_tie_by_ppm(adduct) -> None:
    precursor = 201.007  # exact neutral mass of "CC-like" 200.0 => ~0 ppm
    near = _candidate("CC", 0.8, 200.0)  # ~0 ppm
    far = _candidate("CN", 0.8, 200.05)  # ~250 ppm error
    ranked = rank_candidates([far, near], precursor_mz=precursor, adduct=adduct)
    assert [candidate.canonical_smiles for candidate in ranked] == ["CC", "CN"]


def test_within_tie_threshold_breaks_by_ppm(adduct) -> None:
    precursor = 201.007
    best = _candidate("CC", 0.90000, 200.0)  # ~0 ppm
    close = _candidate("CN", 0.89995, 200.05)  # stays in the tie group
    ranked = rank_candidates([close, best], precursor_mz=precursor, adduct=adduct)
    assert [candidate.canonical_smiles for candidate in ranked] == ["CC", "CN"]


def test_incompatible_mass_is_pushed_below_compatible_within_tie(adduct) -> None:
    precursor = 201.007
    incompatible = _candidate("CN", 0.8, 199.97)  # ~150 ppm -> outside tolerance
    compatible = _candidate("CC", 0.8, 200.0)  # ~1.5 ppm -> inside tolerance
    ranked = rank_candidates(
        [incompatible, compatible], precursor_mz=precursor, adduct=adduct, tolerance_ppm=25.0
    )
    assert [candidate.canonical_smiles for candidate in ranked] == ["CC", "CN"]


def test_tolerance_boundary_orders_compatible_first(adduct) -> None:
    precursor = 201.007
    outside = _candidate("CC", 0.8, 200.002)  # ~15 ppm -> compatible (<= 25)
    inside = _candidate("CN", 0.8, 199.996)  # ~35 ppm -> incompatible
    ranked = rank_candidates(
        [outside, inside], precursor_mz=precursor, adduct=adduct, tolerance_ppm=25.0
    )
    assert ranked[0].canonical_smiles == "CC"


def test_score_gap_beyond_threshold_not_reordered_by_ppm(adduct) -> None:
    precursor = 201.007
    higher_score_far = _candidate("CC", 0.9, 200.6)
    lower_score_near = _candidate("CN", 0.85, 200.0)
    ranked = rank_candidates(
        [lower_score_near, higher_score_far], precursor_mz=precursor, adduct=adduct
    )
    assert [candidate.canonical_smiles for candidate in ranked] == ["CC", "CN"]


def test_missing_precursor_orders_by_smiles_only() -> None:
    ranked = rank_candidates([_candidate("CC", 0.8, 200.0), _candidate("CN", 0.8, 200.05)])
    assert [candidate.canonical_smiles for candidate in ranked] == ["CC", "CN"]


def test_zero_exact_mass_yields_incompatible_last(adduct) -> None:
    precursor = 201.007
    unknown = _candidate("CCl", 0.8, 0.0)  # mass_error_ppm -> inf
    known = _candidate("CC", 0.8, 200.0)
    ranked = rank_candidates([unknown, known], precursor_mz=precursor, adduct=adduct)
    assert [candidate.canonical_smiles for candidate in ranked] == ["CC", "CCl"]


def test_ranking_is_deterministic(adduct) -> None:
    candidates = [
        _candidate("F", 0.75, 100.0),
        _candidate("O", 0.75, 100.01),
        _candidate("N", 0.75, 99.99),
    ]
    first = rank_candidates(list(reversed(candidates)), precursor_mz=101.007, adduct=adduct)
    second = rank_candidates(candidates, precursor_mz=101.007, adduct=adduct)
    assert [candidate.canonical_smiles for candidate in first] == [
        candidate.canonical_smiles for candidate in second
    ]


def test_dedupe_by_inchikey14_preserves_highest_score() -> None:
    candidates = [
        CandidateMolecule(
            canonical_smiles="CCO",
            formula="C2H6O",
            exact_mass=46.0,
            inchikey="LFQSCWFLJHTTHZ-UHFFFAOYSA-N",
            score=0.4,
        ),
        CandidateMolecule(
            canonical_smiles="OCC",
            formula="C2H6O",
            exact_mass=46.0,
            inchikey="LFQSCWFLJHTTHZ-RANDOMXXX-N",
            score=0.9,
        ),
    ]
    ranked = dedupe_by_inchikey14(candidates)
    assert len(ranked) == 1
    assert ranked[0].score == pytest.approx(0.9)
    assert ranked[0].canonical_smiles == "OCC"


def test_dedupe_by_inchikey14_tiebreaks_by_ppm(adduct) -> None:
    precursor = 201.007276466621
    far = CandidateMolecule(
        canonical_smiles="CC",
        formula="",
        exact_mass=200.05,
        inchikey="AAAAAAAAAAAAAA-UHFFFAOYSA-N",
        score=0.8,
    )
    near = CandidateMolecule(
        canonical_smiles="CC",
        formula="",
        exact_mass=200.0,
        inchikey="AAAAAAAAAAAAAA-BBBBBBBBBB-N",
        score=0.8,
    )
    ranked = dedupe_by_inchikey14([far, near], precursor_mz=precursor, adduct=adduct)
    assert len(ranked) == 1
    assert ranked[0].exact_mass == pytest.approx(200.0)

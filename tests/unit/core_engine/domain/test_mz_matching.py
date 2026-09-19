from __future__ import annotations

from core_engine.domain.models.spectrum import Peak
from core_engine.domain.services.mz_matching import (
    matches_mz,
    nearest_idx,
    pair_up_peaks,
)


def test_matches_mz_dalton_tolerance() -> None:
    assert matches_mz(100.0, 100.01, tolerance_da=0.02)
    assert not matches_mz(100.0, 100.05, tolerance_da=0.02)


def test_matches_mz_ppm_tolerance() -> None:
    assert matches_mz(303.0, 303.0012, tolerance_ppm=10)
    assert not matches_mz(303.0, 303.01, tolerance_ppm=10)


def test_nearest_idx_binary_search() -> None:
    reference = [100.0, 200.0, 300.0, 400.0]
    assert nearest_idx(50.0, reference) == 0
    assert nearest_idx(200.0, reference) == 1
    assert nearest_idx(259.0, reference) == 2
    assert nearest_idx(950.0, reference) == 3


def test_pair_up_peaks_only_within_tolerance() -> None:
    query = [Peak(mz=153.018, intensity=100.0), Peak(mz=300.0, intensity=40.0)]
    reference = [Peak(mz=153.019, intensity=900.0)]
    pairs = pair_up_peaks(query, reference, tolerance_da=0.01)
    assert len(pairs) == 1
    assert pairs[0][0].mz == 153.018

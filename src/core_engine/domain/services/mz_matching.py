from __future__ import annotations

from bisect import bisect_left

from core_engine.domain.models.spectrum import Peak

_TOLERANCE_EPS = 1e-9


def tolerance_da_from_ppm(ppm: float, mz: float) -> float:
    """Convert a parts-per-million tolerance into Daltons at a given m/z."""
    return mz * ppm * 1e-6


def matches_mz(
    mz_a: float,
    mz_b: float,
    *,
    tolerance_da: float | None = None,
    tolerance_ppm: float | None = None,
) -> bool:
    """True when two masses agree within the stricter of the given tolerances."""
    if tolerance_ppm is not None:
        tolerance_da = min(
            tolerance_da if tolerance_da is not None else float("inf"),
            tolerance_da_from_ppm(tolerance_ppm, mz_a),
        )
    if tolerance_da is None:
        return False
    return abs(mz_a - mz_b) <= tolerance_da + _TOLERANCE_EPS


def nearest_idx(mz: float, reference_mzs: list[float]) -> int:
    """Index of the reference mass nearest to ``mz`` (binary search)."""
    if not reference_mzs:
        raise ValueError("reference_mzs must not be empty")
    position = bisect_left(reference_mzs, mz)
    if position == 0:
        return 0
    if position == len(reference_mzs):
        return len(reference_mzs) - 1
    before = reference_mzs[position - 1]
    after = reference_mzs[position]
    return position if (after - mz) < (mz - before) else position - 1


def pair_up_peaks(
    query: list[Peak],
    reference: list[Peak],
    *,
    tolerance_da: float | None = None,
    tolerance_ppm: float | None = None,
) -> list[tuple[Peak, Peak]]:
    """Pair query peaks with the nearest reference peak inside the tolerance."""
    sorted_reference = sorted(reference, key=lambda peak: peak.mz)
    reference_mzs = [peak.mz for peak in sorted_reference]
    pairs: list[tuple[Peak, Peak]] = []
    for query_peak in sorted(query, key=lambda peak: peak.mz):
        index = nearest_idx(query_peak.mz, reference_mzs)
        ref_peak = sorted_reference[index]
        if matches_mz(
            query_peak.mz,
            ref_peak.mz,
            tolerance_da=tolerance_da,
            tolerance_ppm=tolerance_ppm,
        ):
            pairs.append((query_peak, ref_peak))
    return pairs

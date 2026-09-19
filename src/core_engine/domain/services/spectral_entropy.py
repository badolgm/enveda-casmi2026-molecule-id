from __future__ import annotations

import math

from core_engine.domain.models.spectrum import Peak
from core_engine.domain.services.mz_matching import pair_up_peaks

_ENTROPY_NORMALIZATION = math.log(2)
_ENTROPY_EXPONENT = 0.65


def _normalized_probabilities(peaks: list[Peak]) -> list[tuple[Peak, float]]:
    total = sum(peak.intensity for peak in peaks)
    if total <= 0:
        return [(peak, 0.0) for peak in peaks]
    return [(peak, peak.intensity / total) for peak in peaks]


def spectral_entropy(peaks: list[Peak]) -> float:
    """Information-theoretic entropy of a spectrum.

    Returns a value in ``[0, 1]`` where 0 is an information-poor (e.g. single
    peak) spectrum and 1 is a maximally uniform distribution.
    """
    if not peaks:
        return 0.0
    entropy = -sum(
        probability * math.log(probability)
        for _, probability in _normalized_probabilities(peaks)
        if probability > 0
    )
    return entropy / (math.log(len(peaks)) or 1.0)


def entropy_similarity(
    reference: list[Peak],
    query: list[Peak],
    *,
    tolerance_da: float | None = None,
    tolerance_ppm: float | None = None,
    mz_power: float = 0.0,
    intensity_power: float = 1.0,
    exponent: float = _ENTROPY_EXPONENT,
) -> float:
    """Entropy-augmented dot-product similarity in the spirit of Li-Xu (2019).

    Each spectrum's intensities are first rescaled by their own probability mass
    raised to ``exponent``, then matched peaks contribute to a dot product. The
    result is symmetric in the interval ``[0, 1]``.
    """
    if not reference or not query:
        return 0.0

    def transform(peaks: list[Peak]) -> list[tuple[float, float]]:
        transformed: list[tuple[float, float]] = []
        for peak, probability in _normalized_probabilities(peaks):
            value = peak.intensity * (probability**exponent)
            transformed.append((peak.mz**mz_power, value**intensity_power))
        return transformed

    reference_t = transform(reference)
    query_t = transform(query)
    matched = pair_up_peaks(
        query,
        reference,
        tolerance_da=tolerance_da,
        tolerance_ppm=tolerance_ppm,
    )
    if not matched:
        return 0.0

    query_map = {id(peak): value[1] for peak, value in zip(query, query_t)}
    reference_map = {id(peak): value[1] for peak, value in zip(reference, reference_t)}

    dot = 0.0
    reference_norm = math.sqrt(sum(value * value for _, value in reference_t))
    query_norm = math.sqrt(sum(value * value for _, value in query_t))
    if reference_norm <= 0 or query_norm <= 0:
        return 0.0
    for query_peak, ref_peak in matched:
        dot += query_map[id(query_peak)] * reference_map[id(ref_peak)]
    return dot / (reference_norm * query_norm)

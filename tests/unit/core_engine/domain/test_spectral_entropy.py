from __future__ import annotations

import pytest

from core_engine.domain.models.spectrum import Peak
from core_engine.domain.services.spectral_entropy import spectral_entropy


def test_empty_spectrum_has_zero_entropy() -> None:
    assert spectral_entropy([]) == 0.0


def test_single_peak_has_null_entropy() -> None:
    assert spectral_entropy([Peak(mz=100.0, intensity=999.0)]) == 0.0


def test_uniform_spectrum_is_maximally_entropic() -> None:
    peaks = [Peak(mz=float(index), intensity=1.0) for index in range(1, 5)]
    assert spectral_entropy(peaks) == pytest.approx(1.0)


def test_entropy_decreases_when_distribution_becomes_bimodal() -> None:
    uniform = [Peak(mz=float(index), intensity=1.0) for index in range(1, 5)]
    skewed = [Peak(mz=100.0, intensity=100.0), Peak(mz=200.0, intensity=1.0)]
    assert spectral_entropy(skewed) < spectral_entropy(uniform)

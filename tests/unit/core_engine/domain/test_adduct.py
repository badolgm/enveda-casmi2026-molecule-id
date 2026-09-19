from __future__ import annotations

import pytest

from core_engine.domain.models.adduct import (
    ADDUCT_M_MINUS_H,
    ADDUCT_M_PLUS_H,
    ADDUCT_M_PLUS_NA,
    Adduct,
    get_adduct,
)


def test_neutral_mass_from_precursor_for_protonation() -> None:
    assert ADDUCT_M_PLUS_H.neutral_mass_from_precursor(303.0499) == pytest.approx(
        302.0426, abs=1e-3
    )


def test_precursor_mz_from_neutral_roundtrip() -> None:
    neutral_mass = 302.042653
    mz = ADDUCT_M_PLUS_H.precursor_mz_from_neutral(neutral_mass)
    assert ADDUCT_M_PLUS_H.neutral_mass_from_precursor(mz) == pytest.approx(neutral_mass, rel=1e-12)


def test_sodium_adduct_shifts_by_sodium_mass() -> None:
    neutral = 194.080376
    expected_mz = neutral + 22.9897692820
    assert ADDUCT_M_PLUS_NA.precursor_mz_from_neutral(neutral) == pytest.approx(expected_mz)


def test_negative_adduct_de_protonation() -> None:
    neutral = 180.042259
    mz = ADDUCT_M_MINUS_H.precursor_mz_from_neutral(neutral)
    assert mz == pytest.approx(neutral - 1.007276466621)
    assert ADDUCT_M_MINUS_H.neutral_mass_from_precursor(mz) == pytest.approx(neutral)


def test_get_adduct_resolves_registry_and_falls_back() -> None:
    assert get_adduct("[M+Na]+").name == "[M+Na]+"
    fallback = Adduct(name="[M+H]+", mass_shift=1.007276466621, charge=1)
    assert get_adduct("[M+Pb]+1", default=fallback) is fallback

from __future__ import annotations

import logging

import pytest

from core_engine.domain.models.adduct import (
    ADDUCT_M_MINUS_H,
    ADDUCT_M_PLUS_CH2O2_MINUS_H,
    ADDUCT_M_PLUS_CL,
    ADDUCT_M_PLUS_H,
    ADDUCT_M_PLUS_K,
    ADDUCT_M_PLUS_NA,
    ADDUCT_M_PLUS_NH4,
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


def test_ammonium_adduct_roundtrip() -> None:
    neutral = 300.0
    mz = ADDUCT_M_PLUS_NH4.precursor_mz_from_neutral(neutral)
    assert mz == pytest.approx(neutral + 18.033825553)
    assert ADDUCT_M_PLUS_NH4.neutral_mass_from_precursor(mz) == pytest.approx(neutral, rel=1e-12)


def test_chloride_adduct_roundtrip() -> None:
    neutral = 300.0
    mz = ADDUCT_M_PLUS_CL.precursor_mz_from_neutral(neutral)
    assert mz == pytest.approx(neutral + 34.9694012599)
    assert ADDUCT_M_PLUS_CL.neutral_mass_from_precursor(mz) == pytest.approx(neutral, rel=1e-12)


def test_formate_adduct_roundtrip() -> None:
    neutral = 300.0
    mz = ADDUCT_M_PLUS_CH2O2_MINUS_H.precursor_mz_from_neutral(neutral)
    assert mz == pytest.approx(neutral + 44.998202837)
    assert ADDUCT_M_PLUS_CH2O2_MINUS_H.neutral_mass_from_precursor(mz) == pytest.approx(
        neutral, rel=1e-12
    )


def test_get_adduct_resolves_known_test_adducts() -> None:
    assert get_adduct("[M+H]+") is ADDUCT_M_PLUS_H
    assert get_adduct("[M+Na]+") is ADDUCT_M_PLUS_NA
    assert get_adduct("[M+K]+") is ADDUCT_M_PLUS_K
    assert get_adduct("[M-H]-") is ADDUCT_M_MINUS_H
    assert get_adduct("[M+NH4]+") is ADDUCT_M_PLUS_NH4
    assert get_adduct("[M+Cl]-") is ADDUCT_M_PLUS_CL
    assert get_adduct("[M+CH2O2-H]-") is ADDUCT_M_PLUS_CH2O2_MINUS_H


def test_get_adduct_warns_and_falls_back_for_unknown(caplog) -> None:
    fallback = Adduct(name="[M+H]+", mass_shift=1.007276466621, charge=1)
    with caplog.at_level(logging.WARNING):
        resolved = get_adduct("[M+Pb]+1", default=fallback)
    assert resolved is fallback
    assert "Unknown adduct" in caplog.text
    assert "[M+Pb]+1" in caplog.text


def test_get_adduct_strict_raises_for_unknown() -> None:
    with pytest.raises(ValueError, match="Unknown adduct"):
        get_adduct("[M+Pb]+1", strict=True)

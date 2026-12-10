from __future__ import annotations

import logging
from dataclasses import dataclass

LOGGER = logging.getLogger("core_engine.domain.models.adduct")

_PROTON_MASS = 1.007276466621
_SODIUM_MASS = 22.9897692820
_POTASSIUM_MASS = 38.9637064864
_AMMONIUM_MASS = 18.033825553  # NH4+
_CHLORIDE_MASS = 34.9694012599  # 35Cl-
_FORMATE_MASS = 44.998202837  # CH2O2 - H+ (formate adduct)


@dataclass(frozen=True)
class Adduct:
    """Value object describing an ionisation species.

    ``mass_shift`` is the ionic mass added to (or removed from) the neutral
    molecule and ``charge`` is the absolute charge magnitude. Precursor m/z is
    therefore always a positive convention value:
    ``m/z = (neutral_mass + mass_shift) / charge``.
    """

    name: str
    mass_shift: float
    charge: int

    def neutral_mass_from_precursor(self, precursor_mz: float) -> float:
        """Derive the neutral monoisotopic mass from an observed precursor m/z."""
        return precursor_mz * self.charge - self.mass_shift

    def precursor_mz_from_neutral(self, neutral_mass: float) -> float:
        """Compute the expected precursor m/z of a neutral mass for this adduct."""
        return (neutral_mass + self.mass_shift) / self.charge


ADDUCT_M_PLUS_H = Adduct(name="[M+H]+", mass_shift=_PROTON_MASS, charge=1)
ADDUCT_M_PLUS_NA = Adduct(name="[M+Na]+", mass_shift=_SODIUM_MASS, charge=1)
ADDUCT_M_PLUS_K = Adduct(name="[M+K]+", mass_shift=_POTASSIUM_MASS, charge=1)
ADDUCT_M_PLUS_NH4 = Adduct(name="[M+NH4]+", mass_shift=_AMMONIUM_MASS, charge=1)
ADDUCT_M_MINUS_H = Adduct(name="[M-H]-", mass_shift=-_PROTON_MASS, charge=1)
ADDUCT_M_PLUS_CL = Adduct(name="[M+Cl]-", mass_shift=_CHLORIDE_MASS, charge=1)
ADDUCT_M_PLUS_CH2O2_MINUS_H = Adduct(name="[M+CH2O2-H]-", mass_shift=_FORMATE_MASS, charge=1)

ADDUCTS: dict[str, Adduct] = {
    adduct.name: adduct
    for adduct in (
        ADDUCT_M_PLUS_H,
        ADDUCT_M_PLUS_NA,
        ADDUCT_M_PLUS_K,
        ADDUCT_M_PLUS_NH4,
        ADDUCT_M_MINUS_H,
        ADDUCT_M_PLUS_CL,
        ADDUCT_M_PLUS_CH2O2_MINUS_H,
    )
}


def get_adduct(name: str, *, default: Adduct = ADDUCT_M_PLUS_H, strict: bool = False) -> Adduct:
    """Resolve an adduct by name.

    Unknown adducts are never silently accepted: ``strict=True`` raises
    ``ValueError``; otherwise a warning is logged and ``default`` is returned.
    """
    resolved = ADDUCTS.get(name)
    if resolved is not None:
        return resolved
    message = f"Unknown adduct {name!r}; falling back to default {default.name!r}."
    if strict:
        raise ValueError(message)
    LOGGER.warning(message)
    return default

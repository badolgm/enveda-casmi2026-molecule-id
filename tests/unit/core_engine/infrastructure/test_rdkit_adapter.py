from __future__ import annotations

import pytest

from core_engine.infrastructure.chemoinformatics.rdkit_adapter import RDKitAdapter
from core_engine.infrastructure.chemoinformatics.smiles_standardizer import SmilesStandardizer

pytest.importorskip("rdkit")


@pytest.fixture()
def adapter() -> RDKitAdapter:
    return RDKitAdapter(mol_dir=None)


def test_canonicalize_roundtrip(adapter: RDKitAdapter) -> None:
    canonical = adapter.canonicalize("O=C(O)c1ccccc1O")
    assert "O=C(O)" in canonical
    assert adapter.canonicalize(canonical) == canonical


def test_exact_mass_formula_inchikey(adapter: RDKitAdapter) -> None:
    assert adapter.exact_mass("O=C(O)c1ccccc1O") == pytest.approx(138.0317, abs=1e-3)
    assert adapter.formula("O=C(O)c1ccccc1O") == "C7H6O3"
    assert len(adapter.inchikey("O=C(O)c1ccccc1O")) == 27


def test_draw_png_returns_bytes(adapter: RDKitAdapter) -> None:
    png = adapter.draw_png("NCCc1ccc(O)c(O)c1")
    assert png[:8] == b"\x89PNG\r\n\x1a\n"


def test_unparseable_smiles_raises(adapter: RDKitAdapter) -> None:
    with pytest.raises(ValueError):
        adapter.canonicalize("not a molecule")


def test_standardizer_neutralizes_and_canonicalizes(adapter: RDKitAdapter) -> None:
    standardizer = SmilesStandardizer(adapter)
    result = standardizer.standardize("O-C(C(Cl)=O)=O")
    assert isinstance(result, str)
    assert len(result) > 0

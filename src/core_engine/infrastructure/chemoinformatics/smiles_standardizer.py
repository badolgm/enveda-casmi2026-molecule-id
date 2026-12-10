from __future__ import annotations

from core_engine.infrastructure.chemoinformatics.rdkit_adapter import RDKitAdapter

_NEUTRALIZATION_PATTERNS = (
    ("[+;!H0:1]~[*:2]", "[*:2]"),
    ("[-;!H0:1]~[*:2]", "[*:2]"),
)


class SmilesStandardizer:
    """Canonicalizes and neutralizes SMILES via the RDKit adapter.

    Neutralization strips unpaired formal charges so that candidate molecules
    are comparable regardless of the exact charge state they were stored with.
    """

    def __init__(self, adapter: RDKitAdapter) -> None:
        self._adapter = adapter

    def standardize(self, smiles: str) -> str:
        """Return a canonical, neutralized SMILES or raise for unparseable input."""
        if not self._adapter.is_available:
            raise RuntimeError("RDKit is required for SMILES standardization.")
        chem = self._adapter.rdkit["Chem"]
        molecules = [chem.MolFromSmiles(smiles)]
        if molecules[0] is None:
            raise ValueError(f"Unparseable SMILES: {smiles}")
        for pattern, replacement in _NEUTRALIZATION_PATTERNS:
            sub_species: list = []
            replacement_mol = chem.MolFromSmiles(replacement)
            for molecule in molecules:
                sub_species.extend(
                    chem.ReplaceSubstructs(
                        molecule,
                        chem.MolFromSmarts(pattern),
                        replacement_mol,
                        replaceAll=True,
                    )
                )
            molecules = [molecule for molecule in sub_species if molecule is not None]
        uncharged = max(molecules, key=lambda mol: mol.GetNumHeavyAtoms())
        return self._adapter.canonicalize(chem.MolToSmiles(uncharged))

    def standardize_tautomer(self, smiles: str) -> str:
        """Return a tautomer-canonical, neutralized SMILES."""
        return self._adapter.canonicalize_tautomer(self.standardize(smiles))

    def inchikey14(self, smiles: str, *, tautomer_aware: bool = True) -> str:
        """Return the 14-char InChIKey connectivity block for a SMILES string."""
        return self._adapter.inchikey14(smiles, tautomer_aware=tautomer_aware)

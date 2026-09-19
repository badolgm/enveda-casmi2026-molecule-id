from __future__ import annotations

from pathlib import Path


class RdkitUnavailableError(RuntimeError):
    """Raised when RDKit is required but not installed."""


class RDKitAdapter:
    """Cheminformatics adapter isolating all RDKit usage behind one facade.

    RDKit is imported lazily so the platform boots without it; structure and
    property operations fail only when actually invoked.
    """

    def __init__(self, mol_dir: str | Path, draw_width: int = 480, draw_height: int = 360) -> None:
        self._mol_dir = Path(mol_dir) if mol_dir else None
        self._draw_width = draw_width
        self._draw_height = draw_height
        self._rdkit = None

    @property
    def is_available(self) -> bool:
        return self._import_rdkit() is not None

    @property
    def rdkit(self) -> dict:
        """The lazily imported RDKit modules, or None when unavailable."""
        module_map = self._import_rdkit()
        if module_map is None:
            raise RdkitUnavailableError("RDKit is not installed; install with `pip install rdkit`.")
        return module_map

    def _import_rdkit(self):
        if self._rdkit is None:
            try:
                from rdkit import Chem
                from rdkit.Chem import Draw, Descriptors, rdMolDescriptors
                from rdkit.Chem.rdmolfiles import MolFromSmiles

                self._rdkit = {
                    "Chem": Chem,
                    "Draw": Draw,
                    "Descriptors": Descriptors,
                    "rdMolDescriptors": rdMolDescriptors,
                    "MolFromSmiles": MolFromSmiles,
                }
            except ImportError:
                self._rdkit = False
        return self._rdkit or None

    def _mol(self, smiles: str):
        rdkit = self._import_rdkit()
        if rdkit is None:
            raise RdkitUnavailableError("RDKit is not installed; install with `pip install rdkit`.")
        molecule = rdkit["MolFromSmiles"](smiles)
        if molecule is None:
            raise ValueError(f"Unparseable SMILES: {smiles}")
        return molecule

    def canonicalize(self, smiles: str) -> str:
        """Return the RDKit canonical SMILES (no stereo normalization)."""
        return self.rdkit["Chem"].MolToSmiles(self._mol(smiles), isomericSmiles=True)

    def exact_mass(self, smiles: str) -> float:
        """Monoisotopic exact mass of the molecule."""
        return self.rdkit["rdMolDescriptors"].CalcExactMolWt(self._mol(smiles))

    def formula(self, smiles: str) -> str:
        """Hill-formula string of the molecule."""
        return self.rdkit["rdMolDescriptors"].CalcMolFormula(self._mol(smiles))

    def inchikey(self, smiles: str) -> str:
        """Standard InChIKey of the molecule."""
        return self.rdkit["Chem"].MolToInchiKey(self._mol(smiles))

    def draw_png(self, smiles: str) -> bytes:
        """Render a 2D structure image (PNG bytes) for the dashboard and API."""
        molecule = self._mol(smiles)
        drawer = self.rdkit["Draw"].rdMolDraw2D.MolDraw2DCairo(self._draw_width, self._draw_height)
        drawer.DrawMolecule(molecule)
        drawer.FinishDrawing()
        return drawer.GetDrawingText()

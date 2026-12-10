from __future__ import annotations

import logging
from pathlib import Path

LOGGER = logging.getLogger("core_engine.infrastructure.chemoinformatics.rdkit_adapter")

# Strict CPK scientific palette keyed by atomic number (RDKit setAtomPalette):
# the carbon backbone and all bonds render in crisp slate white, heteroatoms in
# vivid convention colors that pop on the dark-navy glass canvas below.
DRAW_BACKGROUND_RGB = (0.059, 0.090, 0.165)
ELEMENT_PALETTE: dict[int, tuple[float, float, float]] = {
    6: (0.886, 0.910, 0.941),  # C   #e2e8f0 slate white
    8: (1.0, 0.0, 0.498),  # O   #ff007f magenta
    7: (0.0, 0.953, 1.0),  # N   #00f3ff cyan
    16: (0.918, 0.702, 0.031),  # S   #eab308 scientific yellow
    17: (0.133, 0.773, 0.369),  # Cl  #22c55e halogen green
    9: (0.639, 0.902, 0.208),  # F   #a3e635 lime green
    15: (0.976, 0.451, 0.086),  # P   #f97316 vivid orange
    35: (1.0, 0.549, 0.0),  # Br  #ff8c00 bright orange
}
EXPECTED_RDKIT_VERSION = "2026.03.3"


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
        self._version_checked = False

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
                from rdkit import Chem, DataStructs, rdBase
                from rdkit.Chem import (
                    AllChem,
                    Draw,
                    Descriptors,
                    MACCSkeys,
                    rdFingerprintGenerator,
                    rdMolDescriptors,
                )
                from rdkit.Chem.MolStandardize import rdMolStandardize
                from rdkit.Chem.rdmolfiles import MolFromSmiles

                self._rdkit = {
                    "Chem": Chem,
                    "DataStructs": DataStructs,
                    "AllChem": AllChem,
                    "Draw": Draw,
                    "Descriptors": Descriptors,
                    "MACCSkeys": MACCSkeys,
                    "rdFingerprintGenerator": rdFingerprintGenerator,
                    "rdMolDescriptors": rdMolDescriptors,
                    "MolFromSmiles": MolFromSmiles,
                    "rdMolStandardize": rdMolStandardize,
                    "rdBase": rdBase,
                }
            except ImportError:
                self._rdkit = False
        module_map = self._rdkit or None
        if module_map is not None and not self._version_checked:
            self._version_checked = True
            self._check_version(module_map)
        return module_map

    @staticmethod
    def _check_version(module_map: dict) -> None:
        version = str(getattr(module_map.get("rdBase"), "rdkitVersion", "unknown"))
        if version != EXPECTED_RDKIT_VERSION:
            LOGGER.warning(
                "RDKit version %s differs from expected %s; results may vary.",
                version,
                EXPECTED_RDKIT_VERSION,
            )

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

    def canonicalize_tautomer(self, smiles: str) -> str:
        """Return a tautomer-canonical SMILES, falling back to plain canonicalization."""
        rdkit = self.rdkit
        molecule = self._mol(smiles)
        try:
            enumerator = rdkit["rdMolStandardize"].TautomerEnumerator()
            molecule = enumerator.Canonicalize(molecule)
        except Exception as error:  # non-fatal: keep a canonical non-tautomer form
            LOGGER.warning("Tautomer canonicalization failed for %r: %s", smiles, error)
        return rdkit["Chem"].MolToSmiles(molecule, isomericSmiles=True)

    def inchikey(self, smiles: str) -> str:
        """Standard InChIKey of the molecule."""
        return self.rdkit["Chem"].MolToInchiKey(self._mol(smiles))

    def inchikey14(self, smiles: str, *, tautomer_aware: bool = True) -> str:
        """Return the 14-char InChIKey connectivity block for a SMILES string."""
        canonical = (
            self.canonicalize_tautomer(smiles) if tautomer_aware else self.canonicalize(smiles)
        )
        return self.inchikey14_from_inchikey(self.inchikey(canonical))

    @staticmethod
    def inchikey14_from_inchikey(inchikey: str | None) -> str:
        """Extract the 14-char connectivity block from an InChIKey."""
        if not inchikey:
            return ""
        value = str(inchikey).strip()
        if not value:
            return ""
        return value.split("-", 1)[0]

    def exact_mass(self, smiles: str) -> float:
        """Monoisotopic exact mass of the molecule."""
        return self.rdkit["rdMolDescriptors"].CalcExactMolWt(self._mol(smiles))

    def formula(self, smiles: str) -> str:
        """Hill-formula string of the molecule."""
        return self.rdkit["rdMolDescriptors"].CalcMolFormula(self._mol(smiles))

    def smiles_to_morgan_fp(self, smiles: str, *, radius: int = 2, n_bits: int = 2048):
        """Morgan (ECFP) fingerprint as an RDKit ``ExplicitBitVect``.

        Radius-2 ECFP over 2048 bits is the standard structural encoding for
        Tanimoto-based library retrieval.
        """
        molecule = self._mol(smiles)
        generator = self.rdkit["rdFingerprintGenerator"].GetMorganGenerator(
            radius=radius, fpSize=n_bits
        )
        return generator.GetFingerprint(molecule)

    def smiles_to_maccs_keys(self, smiles: str):
        """MACCS structural keys fingerprint (167 bits)."""
        return self.rdkit["MACCSkeys"].GenMACCSKeys(self._mol(smiles))

    def morgan_bit_set(self, smiles: str, *, radius: int = 2, n_bits: int = 2048) -> set[int]:
        """Set of on-bits for a Morgan fingerprint (low-memory voting form)."""
        fingerprint = self.smiles_to_morgan_fp(smiles, radius=radius, n_bits=n_bits)
        return set(fingerprint.GetOnBits())

    def explicit_bit_vect(self, bits: set[int] | frozenset[int] | list[int], *, n_bits: int = 2048):
        """Rebuild an ``ExplicitBitVect`` from an on-bit set (for vectorized scoring)."""
        fingerprint = self.rdkit["DataStructs"].ExplicitBitVect(n_bits)
        for bit in bits:
            if 0 <= int(bit) < n_bits:
                fingerprint.SetBit(int(bit))
        return fingerprint

    def tanimoto_similarity(self, fp_a, fp_b) -> float:
        """Tanimoto similarity in ``[0, 1]`` between two RDKit fingerprints."""
        return float(self.rdkit["DataStructs"].TanimotoSimilarity(fp_a, fp_b))

    def tanimoto_similarities(self, query_fp, fingerprints) -> list[float]:
        """Vectorized Tanimoto of one fingerprint against many (bulk)."""
        fingerprints = list(fingerprints)
        if not fingerprints:
            return []
        return [
            float(similarity)
            for similarity in self.rdkit["DataStructs"].BulkTanimotoSimilarity(
                query_fp, fingerprints
            )
        ]

    def draw_png(self, smiles: str) -> bytes:
        """Render a 2D structure image (PNG bytes) for the dashboard and API."""
        molecule = self._mol(smiles)
        drawer = self.rdkit["Draw"].rdMolDraw2D.MolDraw2DCairo(self._draw_width, self._draw_height)
        options = drawer.drawOptions()
        options.setBackgroundColour(DRAW_BACKGROUND_RGB)
        options.setAtomPalette(ELEMENT_PALETTE)
        options.bondLineWidth = 2
        options.padding = 0.08
        drawer.DrawMolecule(molecule)
        drawer.FinishDrawing()
        return drawer.GetDrawingText()

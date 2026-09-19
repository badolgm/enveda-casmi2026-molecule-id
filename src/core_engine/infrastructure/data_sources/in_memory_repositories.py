from __future__ import annotations

from core_engine.application.ports.repository import (
    CandidateRepositoryPort,
    SpectrumNotFoundError,
    SpectrumRepositoryPort,
)
from core_engine.domain.models.adduct import Adduct, get_adduct
from core_engine.domain.models.candidate import CandidateMolecule
from core_engine.domain.models.spectrum import MSSpectrum, Peak

MOCK_CANDIDATES: list[dict] = [
    {
        "name": "Adenine",
        "smiles": "Nc1ncnc2[nH]cnc12",
        "formula": "C5H5N5",
        "exact_mass": 135.054495,
    },
    {
        "name": "Caffeine",
        "smiles": "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
        "formula": "C8H10N4O2",
        "exact_mass": 194.080376,
    },
    {
        "name": "Dopamine",
        "smiles": "NCCc1ccc(O)c(O)c1",
        "formula": "C8H11NO2",
        "exact_mass": 153.078979,
    },
    {"name": "Histamine", "smiles": "NCCc1c[nH]cn1", "formula": "C5H9N3", "exact_mass": 111.079647},
    {
        "name": "Nicotine",
        "smiles": "CN1CCCC1c1cccnc1",
        "formula": "C10H14N2",
        "exact_mass": 162.115698,
    },
    {
        "name": "Quinine",
        "smiles": "COC1=CC2=C(C=CN=C2C=C1)[C@@H](O)C3CC4CCN3C[C@@H]4C=C",
        "formula": "C20H24N2O2",
        "exact_mass": 324.183778,
    },
    {
        "name": "Salicylic acid",
        "smiles": "O=C(O)c1ccccc1O",
        "formula": "C7H6O3",
        "exact_mass": 138.031694,
    },
    {
        "name": "Aspirin",
        "smiles": "CC(=O)Oc1ccccc1C(=O)O",
        "formula": "C9H8O4",
        "exact_mass": 180.042259,
    },
    {
        "name": "Vanillin",
        "smiles": "COc1cc(C=O)ccc1O",
        "formula": "C8H8O3",
        "exact_mass": 152.047344,
    },
    {
        "name": "Cinnamic acid",
        "smiles": "O=C(O)/C=C/c1ccccc1",
        "formula": "C9H8O2",
        "exact_mass": 148.052429,
    },
    {
        "name": "Galactose",
        "smiles": "OC[C@H]1OC(O)[C@@H](O)[C@@H](O)[C@@H]1O",
        "formula": "C6H12O6",
        "exact_mass": 180.063388,
    },
    {
        "name": "Quercetin",
        "smiles": "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
        "formula": "C15H10O7",
        "exact_mass": 302.042653,
    },
    {
        "name": "Kaempferol",
        "smiles": "O=c1c(O)c(-c2ccc(O)cc2)oc2cc(O)cc(O)c12",
        "formula": "C15H10O6",
        "exact_mass": 286.047738,
    },
    {
        "name": "Catechin",
        "smiles": "OC1Cc2c(O)cc(O)cc2OC1c1ccc(O)c(O)c1",
        "formula": "C15H14O6",
        "exact_mass": 290.079038,
    },
    {
        "name": "Hesperetin",
        "smiles": "COC1=C(C=C2C(=C1)C(=O)CC(O2)C3=CC(=C(C=C3)O)O)O",
        "formula": "C16H14O6",
        "exact_mass": 302.079038,
    },
    {
        "name": "Naringenin",
        "smiles": "C1C(=O)c2cc(O)cc(O)c2O[C@@H]1c1ccc(O)cc1",
        "formula": "C15H12O5",
        "exact_mass": 272.068474,
    },
    {
        "name": "Naproxen",
        "smiles": "COc1ccc2cc(C(C)C(=O)O)ccc2c1",
        "formula": "C14H14O3",
        "exact_mass": 230.094294,
    },
    {
        "name": "Propranolol",
        "smiles": "CC(C)NCC(O)COc1cccc2ccccc12",
        "formula": "C16H21NO2",
        "exact_mass": 259.157229,
    },
    {
        "name": "Metoprolol",
        "smiles": "COCCc1ccc(OCC(O)CNC(C)C)cc1",
        "formula": "C15H25NO3",
        "exact_mass": 267.183442,
    },
    {
        "name": "Lidocaine",
        "smiles": "CCN(CC)C(=O)CNc1c(C)cccc1C",
        "formula": "C14H22N2O",
        "exact_mass": 234.173214,
    },
    {
        "name": "Atrazine",
        "smiles": "CCNC1=NC(=NC(=N1)NC(C)C)Cl",
        "formula": "C8H14ClN5",
        "exact_mass": 215.093759,
    },
    {
        "name": "Cholesterol",
        "smiles": "CC(C)CCCC(C)C1CCC2C1(CCC3C2CC=C4C3(CCC(C4)O)C)C",
        "formula": "C27H46O",
        "exact_mass": 386.354866,
    },
    {
        "name": "Testosterone",
        "smiles": "CC12CCC3C(C1CCC2O)CCC4=CC(=O)CCC34C",
        "formula": "C19H28O2",
        "exact_mass": 288.208930,
    },
    {
        "name": "Cortisol",
        "smiles": "C1CC2C3CC4=CC(=O)CC[C@]4(C)CC3CC(O)[C@@]2(C)[C@@]1(C(=O)CO)O",
        "formula": "C21H30O5",
        "exact_mass": 362.209324,
    },
    {
        "name": "Tryptophan",
        "smiles": "N[C@@H](Cc1c[nH]c2ccccc12)C(=O)O",
        "formula": "C11H12N2O2",
        "exact_mass": 204.089878,
    },
]

MOCK_SPECTRA: list[dict] = [
    {
        "spectrum_id": "casmi2026_mock_001",
        "precursor_mz": 303.0499,
        "adduct": "[M+H]+",
        "peaks": [
            (153.0182, 100.0),
            (229.0495, 440.0),
            (257.0445, 610.0),
            (273.0395, 380.0),
            (285.0393, 260.0),
            (303.0499, 999.0),
        ],
        "metadata": {
            "instrument": "Thermo Q-Exactive",
            "collision_energy": "30 NCE",
            "sample": "quercetin-reference",
            "normalized_smiles": "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
            "molecular_formula": "C15H10O7",
            "inchikey": "LCTONWCANYUPML-UHFFFAOYSA-N",
            "inchikey14": "LCTONWCANYUPML",
        },
    },
    {
        "spectrum_id": "casmi2026_mock_002",
        "precursor_mz": 195.0877,
        "adduct": "[M+H]+",
        "peaks": [(110.0713, 210.0), (138.0662, 750.0), (163.0395, 310.0), (195.0877, 999.0)],
        "metadata": {
            "instrument": "Agilent 6546",
            "collision_energy": "20 V",
            "sample": "caffeine-reference",
            "normalized_smiles": "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
            "molecular_formula": "C8H10N4O2",
            "inchikey": "RYYVLZVUVIJVGH-UHFFFAOYSA-N",
            "inchikey14": "RYYVLZVUVIJVGH",
        },
    },
    {
        "spectrum_id": "casmi2026_mock_003",
        "precursor_mz": 154.0863,
        "adduct": "[M+H]+",
        "peaks": [(123.0442, 330.0), (137.0599, 840.0), (154.0863, 999.0)],
        "metadata": {
            "instrument": "SCIEX TripleTOF",
            "collision_energy": "25 V",
            "sample": "dopamine-reference",
            "normalized_smiles": "NCCc1ccc(O)c(O)c1",
            "molecular_formula": "C8H11NO2",
            "inchikey": "VYFYYTLLBUKJAL-UHFFFAOYSA-N",
            "inchikey14": "VYFYYTLLBUKJAL",
        },
    },
    {
        "spectrum_id": "casmi2026_mock_004",
        "precursor_mz": 235.1805,
        "adduct": "[M+H]+",
        "peaks": [
            (86.0964, 870.0),
            (120.0807, 260.0),
            (148.0757, 540.0),
            (192.1017, 300.0),
            (235.1805, 999.0),
        ],
        "metadata": {
            "instrument": "Waters Synapt",
            "collision_energy": "15 eV",
            "sample": "lidocaine-reference",
            "normalized_smiles": "CCN(CC)C(=O)CNc1c(C)cccc1C",
            "molecular_formula": "C14H22N2O",
            "inchikey": "NNJVILVZKWQKEM-UHFFFAOYSA-N",
            "inchikey14": "NNJVILVZKWQKEM",
        },
    },
    {
        "spectrum_id": "casmi2026_mock_005",
        "precursor_mz": 231.1016,
        "adduct": "[M+H]+",
        "peaks": [(170.1091, 210.0), (185.0961, 760.0), (213.0910, 220.0), (231.1016, 999.0)],
        "metadata": {
            "instrument": "Thermo Q-Exactive",
            "collision_energy": "35 NCE",
            "sample": "naproxen-reference",
            "normalized_smiles": "COc1ccc2cc(C(C)C(=O)O)ccc2c1",
            "molecular_formula": "C14H14O3",
            "inchikey": "CMZUMMHUZWDYBV-UHFFFAOYSA-N",
            "inchikey14": "CMZUMMHUZWDYBV",
        },
    },
    {
        "spectrum_id": "casmi2026_mock_006",
        "precursor_mz": 387.3621,
        "adduct": "[M+H]+",
        "peaks": [
            (133.1012, 180.0),
            (161.1324, 240.0),
            (369.3516, 710.0),
            (385.3466, 230.0),
            (387.3621, 999.0),
        ],
        "metadata": {
            "instrument": "SCIEX TripleTOF",
            "collision_energy": "30 V",
            "sample": "cholesterol-reference",
            "normalized_smiles": "CC(C)CCCC(C)C1CCC2C1(CCC3C2CC=C4C3(CCC(C4)O)C)C",
            "molecular_formula": "C27H46O",
            "inchikey": "HVYWMOMLDIMFJA-DPAQBDIFSA-N",
            "inchikey14": "HVYWMOMLDIMFJA",
        },
    },
]


class InMemoryCandidateRepository(CandidateRepositoryPort):
    """Deterministic in-memory candidate library adapter for dev and tests."""

    def __init__(self, records: list[dict] | None = None) -> None:
        self._candidates = [
            CandidateMolecule(
                canonical_smiles=record["smiles"],
                formula=record["formula"],
                exact_mass=record["exact_mass"],
                name=record["name"],
                inchikey=None,
                source="mock-library",
            )
            for record in (records or MOCK_CANDIDATES)
        ]

    def search_by_precursor_mz(
        self,
        precursor_mz: float,
        adduct: Adduct,
        tolerance_ppm: float,
    ) -> list[CandidateMolecule]:
        return [
            candidate
            for candidate in self._candidates
            if candidate.mass_error_ppm(precursor_mz, adduct) <= tolerance_ppm
        ]

    def list_all(self, limit: int | None = None) -> list[CandidateMolecule]:
        candidates = list(self._candidates)
        return candidates[:limit] if limit is not None else candidates


class InMemorySpectrumRepository(SpectrumRepositoryPort):
    """Deterministic in-memory spectrum adapter for dev, tests and the dashboard."""

    def __init__(self, records: list[dict] | None = None) -> None:
        self._spectra: dict[str, MSSpectrum] = {}
        for record in records or MOCK_SPECTRA:
            spectrum = MSSpectrum(
                spectrum_id=record["spectrum_id"],
                precursor_mz=record["precursor_mz"],
                peaks=tuple(Peak(mz=mz, intensity=intensity) for mz, intensity in record["peaks"]),
                adduct=get_adduct(record["adduct"]),
                metadata=record.get("metadata", {}),
            )
            self._spectra[spectrum.spectrum_id] = spectrum

    def get_by_id(self, spectrum_id: str) -> MSSpectrum:
        try:
            return self._spectra[spectrum_id]
        except KeyError as error:
            raise SpectrumNotFoundError(f"Spectrum '{spectrum_id}' not found.") from error

    def list_all(self) -> list[MSSpectrum]:
        return list(self._spectra.values())

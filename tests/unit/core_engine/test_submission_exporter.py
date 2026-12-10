from __future__ import annotations

import csv

import pytest

from core_engine.application.ports.model import MolecularModelPort
from core_engine.application.use_cases.predict_molecule import (
    PredictMoleculeUseCase,
)
from core_engine.domain.models.adduct import ADDUCT_M_PLUS_H
from core_engine.domain.models.candidate import CandidateMolecule
from core_engine.domain.models.spectrum import MSSpectrum, Peak
from core_engine.services.submission_exporter import (
    KAGGLE_COLUMNS,
    SubmissionExporter,
    SubmissionValidationError,
)

_CANDIDATE_SMILES = [
    "CCCOC(=O)c1ccccc1",
    "c1ccc(cc1)CCCCl",
    "CC(C)Cc1ccc(cc1)O",
    "CCN(CC)c1ccc(cc1)N",
    "CCCCOc1ccccc1",
]


class _FakeModel(MolecularModelPort):
    """Deterministic stand-in for a spectral-matching strategy."""

    name = "spectral-matching"

    def __init__(self, candidates: list[CandidateMolecule] | None = None) -> None:
        defaults = [
            CandidateMolecule(
                canonical_smiles=smiles,
                formula="C12H34O5",
                exact_mass=250.156,
                name=None,
                inchikey=f"KEY{index:02d}-UHFFFAOYSA-N",
                source="fake",
                score=1.0 - index * 0.1,
            )
            for index, smiles in enumerate(_CANDIDATE_SMILES)
        ]
        self._candidates = list(candidates) if candidates is not None else defaults

    def predict(self, spectrum: MSSpectrum, top_k: int) -> list[CandidateMolecule]:
        return list(self._candidates[:top_k])


class _FakeTestRepository:
    """Duck-typed ParquetSpectrumRepository limited to the exporter's needs."""

    def __init__(self, molecule_ids: list[str], spectra_per_molecule: int = 1) -> None:
        self._molecule_ids = molecule_ids
        self._spectra_per_molecule = spectra_per_molecule

    def list_molecule_ids(self, limit: int | None = None) -> list[str]:
        return list(self._molecule_ids[:limit])

    def get_spectra_by_molecule(self, molecule_id: str) -> list[MSSpectrum]:
        return [
            MSSpectrum(
                spectrum_id=f"{molecule_id}_spectrum{index}",
                precursor_mz=225.08,
                peaks=(Peak(mz=121.02, intensity=1.0),),
                adduct=ADDUCT_M_PLUS_H,
                metadata={"molecule_id": molecule_id},
            )
            for index in range(self._spectra_per_molecule)
        ]

    def get_by_id(self, spectrum_id: str) -> MSSpectrum:
        raise NotImplementedError

    def list_all(self) -> list[MSSpectrum]:
        raise NotImplementedError


def _build_exporter(
    molecule_ids: list[str],
    *,
    spectra_per_molecule: int = 1,
    top_k: int = 3,
    expected_molecules: int | None = None,
    candidates: list[CandidateMolecule] | None = None,
    verbose: bool = False,
) -> SubmissionExporter:
    model = _FakeModel(candidates)
    repository = _FakeTestRepository(molecule_ids, spectra_per_molecule)
    use_case = PredictMoleculeUseCase(
        spectrum_repository=repository,
        model_ports={model.name: model},
        default_strategy=model.name,
    )
    return SubmissionExporter(
        use_case,
        repository,
        strategy=model.name,
        top_k=top_k,
        expected_molecules=expected_molecules,
        verbose=verbose,
    )


def _read_csv(path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_export_writes_kaggle_schema(tmp_path) -> None:
    exporter = _build_exporter(["m_001", "m_002"], top_k=3)
    target = exporter.export(tmp_path / "submission.csv", expected_molecules=2)

    with target.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == KAGGLE_COLUMNS
        rows = list(reader)
    assert [row["molecule_id"] for row in rows] == ["m_001", "m_002"]
    for row in rows:
        smiles = row["smiles"].split(";")
        assert len(smiles) == 3
        assert smiles == _CANDIDATE_SMILES[:3]


def test_predictions_are_ranked_and_capped_at_top_k(tmp_path) -> None:
    exporter = _build_exporter(["m_001"], top_k=3, expected_molecules=1)
    rows = exporter.export_rows()
    assert rows[0]["smiles"] == ";".join(_CANDIDATE_SMILES[:3])


def test_one_row_per_molecule_despite_replicate_spectra(tmp_path) -> None:
    exporter = _build_exporter(["m_001", "m_002"], spectra_per_molecule=4, top_k=2)
    rows = exporter.export_rows()
    assert len(rows) == 2
    assert {row["molecule_id"] for row in rows} == {"m_001", "m_002"}


def test_duplicate_molecule_ids_rejected(tmp_path) -> None:
    exporter = _build_exporter(["m_001", "m_001"], expected_molecules=None)
    rows = exporter.export_rows()
    with pytest.raises(SubmissionValidationError, match="not unique"):
        SubmissionExporter.verify_rows(rows)


def test_empty_prediction_list_rejected(tmp_path) -> None:
    exporter = _build_exporter(["m_001"], candidates=[], expected_molecules=None)
    with pytest.raises(SubmissionValidationError, match="Empty SMILES tokens are not allowed"):
        exporter.export(tmp_path / "submission.csv")


def test_expected_row_count_enforced(tmp_path) -> None:
    exporter = _build_exporter(["m_001"], expected_molecules=400)
    with pytest.raises(SubmissionValidationError, match="Expected exactly 400"):
        exporter.export(tmp_path / "submission.csv")


def test_verify_rows_detects_column_drift() -> None:
    rows = [{"molecule_id": "m_001", "predictions": "CC"}]
    with pytest.raises(SubmissionValidationError, match="columns"):
        SubmissionExporter.verify_rows(rows)


def test_verify_rows_rejects_null_and_empty_tokens() -> None:
    for bad in ["CC;;O", "CC;NaN;O", "CC;null;O", "CC; ;O"]:
        rows = [{"molecule_id": "m_001", "smiles": bad}]
        with pytest.raises(SubmissionValidationError):
            SubmissionExporter.verify_rows(rows)


def test_export_rows_column_integrity() -> None:
    exporter = _build_exporter(["m_001", "m_002"], top_k=1)
    rows = exporter.export_rows()
    for row in rows:
        assert list(row.keys()) == KAGGLE_COLUMNS
        assert isinstance(row["molecule_id"], str) and row["molecule_id"]
        assert isinstance(row["smiles"], str) and row["smiles"]
        assert " " not in row["smiles"]


def test_validate_submission_file_roundtrip(tmp_path) -> None:
    exporter = _build_exporter(["m_001", "m_002", "m_003"], top_k=2)
    target = exporter.export(tmp_path / "submission.csv", expected_molecules=3)
    summary = SubmissionExporter.validate_submission_file(target)
    assert summary["rows"] == 3
    assert summary["unique_molecule_ids"] == 3
    assert summary["predictions_per_row"] == [2, 2, 2]


def test_validate_submission_file_detects_corruption(tmp_path) -> None:
    exporter = _build_exporter(["m_001", "m_002"], top_k=1)
    target = exporter.export(tmp_path / "submission.csv", expected_molecules=2)
    with target.open("a", encoding="utf-8") as handle:
        handle.write("m_003,\n")
    with pytest.raises(SubmissionValidationError):
        SubmissionExporter.validate_submission_file(target)

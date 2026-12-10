"""Batch Top-25 SMILES inference over the Enveda CASMI 2026 test set.

Produces the official Kaggle ``submission.csv`` schema::

    molecule_id,smiles
    m_005e53,CCO;CC(=O)O;...

This materialises exactly one row per unique ``molecule_id`` with each
``smiles`` cell holding semicolon-separated Top-25 ranked canonical SMILES.
When a molecule has multiple spectra, predictions are aggregated across all
spectra before final deduplication and Top-25 truncation.

All Parquet reads stay lazy and streamed: ``ParquetSpectrumRepository`` uses
Polars lazy scans scoped to a single molecule, so memory and open handles remain
bounded even against the ~2.5M-row training reference library.
"""

from __future__ import annotations

import csv
import logging
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

from core_engine.application.use_cases.predict_molecule import (
    PredictMoleculeRequest,
    PredictMoleculeUseCase,
)
from core_engine.domain.models.candidate import CandidateMolecule
from core_engine.domain.models.spectrum import MSSpectrum
from core_engine.domain.services.candidate_ranking import (
    dedupe_by_inchikey14,
    inchikey14,
    rank_candidates,
)

LOGGER = logging.getLogger("core_engine.services.submission_exporter")

KAGGLE_COLUMNS = ["molecule_id", "smiles"]
KAGGLE_TEST_MOLECULE_COUNT = 400
KAGGLE_TOP_K = 25
DEFAULT_STRATEGY = "spectral-matching"


class SubmissionValidationError(RuntimeError):
    """Raised when an exported submission violates the Kaggle schema contract."""


class TestSetRepositoryPort(Protocol):
    """Structural subset of ``ParquetSpectrumRepository`` used for scoring."""

    def list_molecule_ids(self, limit: int | None = None) -> list[str]: ...

    def get_spectra_by_molecule(self, molecule_id: str) -> list[MSSpectrum]: ...


class SubmissionExporter:
    """Run Top-k spectral inference per test molecule and emit Kaggle CSV.

    Parameters
    ----------
    use_case:
        Pre-wired ``PredictMoleculeUseCase`` (production container exposes one
        with the ``"spectral-matching"`` strategy backed by ``train.parquet``).
    test_repository:
        Lazy Parquet-backed access to the scoring spectra.
    strategy:
        Strategy name passed into every ``PredictMoleculeRequest``.
    top_k:
        Number of ranked SMILES written per molecule (25 for the challenge).
    expected_molecules:
        Expected number of unique ``molecule_id`` rows; the export validates the
        writer against this count (400 for the official test set).
    """

    def __init__(
        self,
        use_case: PredictMoleculeUseCase,
        test_repository: TestSetRepositoryPort,
        *,
        strategy: str = DEFAULT_STRATEGY,
        top_k: int = KAGGLE_TOP_K,
        expected_molecules: int | None = KAGGLE_TEST_MOLECULE_COUNT,
        verbose: bool = True,
    ) -> None:
        self._use_case = use_case
        self._test_repository = test_repository
        self._strategy = strategy
        self._top_k = top_k
        self._expected_molecules = expected_molecules
        self._verbose = verbose

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def export_rows(self) -> list[dict[str, str]]:
        """Execute batch inference and return one dict per test molecule.

        Each row has exactly the keys ``molecule_id`` and ``smiles``.
        Predictions from all spectra of a molecule are score-aggregated before
        InChIKey14 deduplication and Top-25 truncation.
        """
        molecule_ids = self._test_repository.list_molecule_ids()
        total = len(molecule_ids)
        rows: list[dict[str, str]] = []
        started_at = time.perf_counter()

        for index, molecule_id in enumerate(molecule_ids, start=1):
            spectra = self._test_repository.get_spectra_by_molecule(molecule_id)
            if not spectra:
                raise SubmissionValidationError(
                    f"molecule_id {molecule_id!r} has no spectra in the test set."
                )
            started = time.perf_counter()
            aggregated = self._aggregate_molecule_candidates(spectra)
            smiles = self._format_predictions(aggregated, self._top_k)
            rows.append({"molecule_id": molecule_id, "smiles": smiles})
            if self._verbose:
                latency_ms = (time.perf_counter() - started) * 1000.0
                LOGGER.info(
                    "[submission] %d/%d %s | %d spectra | %d preds | %.1f ms",
                    index,
                    total,
                    molecule_id,
                    len(spectra),
                    len(smiles.split(";")) if smiles else 0,
                    latency_ms,
                )

        if self._verbose:
            elapsed = time.perf_counter() - started_at
            LOGGER.info(
                "[submission] batch complete: %d molecules in %.1f s (%.2f s/mol)",
                total,
                elapsed,
                elapsed / max(total, 1),
            )
        return rows

    def export(
        self,
        output_path: str | Path | None = None,
        *,
        expected_molecules: int | None = None,
    ) -> Path:
        """Run inference, verify the Kaggle schema, and write ``submission.csv``."""
        rows = self.export_rows()
        effective = self._expected_molecules if expected_molecules is None else expected_molecules
        summary = self.verify_rows(rows, expected_molecules=effective)
        target = Path(output_path) if output_path is not None else Path("submission.csv")
        self._write_csv(target, rows)
        if self._verbose:
            LOGGER.info("[submission] wrote %s (%d rows, %s)", target, len(rows), summary)
        return target

    @staticmethod
    def validate_submission_file(
        path: str | Path, *, expected_molecules: int | None = None
    ) -> dict[str, Any]:
        """Read a ``submission.csv`` back and assert the Kaggle schema contract."""
        target = Path(path)
        with target.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != KAGGLE_COLUMNS:
                raise SubmissionValidationError(
                    f"Unexpected header {reader.fieldnames!r}; expected {KAGGLE_COLUMNS!r}."
                )
            rows = [dict(row) for row in reader]
        return SubmissionExporter.verify_rows(rows, expected_molecules=expected_molecules)

    # ------------------------------------------------------------------ #
    # Aggregation / formatting / verification
    # ------------------------------------------------------------------ #
    def _aggregate_molecule_candidates(
        self, spectra: Sequence[MSSpectrum]
    ) -> list[CandidateMolecule]:
        accumulated: dict[str, dict[str, Any]] = {}
        order: list[str] = []
        for spectrum in spectra:
            result = self._use_case.execute(
                PredictMoleculeRequest(
                    spectrum_id=spectrum.spectrum_id,
                    inline_spectrum=spectrum,
                    strategy=self._strategy,
                    top_k=self._top_k,
                )
            )
            for candidate in result.candidates:
                key = inchikey14(candidate.inchikey) or candidate.canonical_smiles
                if not key:
                    continue
                entry = accumulated.get(key)
                if entry is None:
                    accumulated[key] = {
                        "candidate": candidate,
                        "score": float(candidate.score),
                    }
                    order.append(key)
                else:
                    entry["score"] += float(candidate.score)
                    if candidate.score > entry["candidate"].score:
                        entry["candidate"] = candidate
        merged = [
            CandidateMolecule(
                canonical_smiles=entry["candidate"].canonical_smiles,
                formula=entry["candidate"].formula,
                exact_mass=entry["candidate"].exact_mass,
                name=entry["candidate"].name,
                inchikey=entry["candidate"].inchikey,
                source=entry["candidate"].source,
                score=round(entry["score"], 6),
            )
            for key in order
            for entry in [accumulated[key]]
        ]
        representative = spectra[0]
        merged = dedupe_by_inchikey14(
            merged,
            precursor_mz=representative.precursor_mz,
            adduct=representative.adduct,
        )
        return rank_candidates(
            merged,
            precursor_mz=representative.precursor_mz,
            adduct=representative.adduct,
        )

    @staticmethod
    def _format_predictions(candidates: Sequence[CandidateMolecule], top_k: int) -> str:
        smiles: list[str] = []
        for candidate in candidates:
            value = str(candidate.canonical_smiles or "").strip()
            if not value:
                continue
            smiles.append(value)
            if len(smiles) >= top_k:
                break
        return ";".join(smiles)

    @staticmethod
    def _split_smiles(cell: str) -> list[str]:
        return [token.strip() for token in str(cell).split(";")]

    @staticmethod
    def verify_rows(
        rows: Sequence[dict[str, str]],
        *,
        expected_molecules: int | None = None,
    ) -> dict[str, Any]:
        """Enforce the submission contract; raise ``SubmissionValidationError`` on breach."""
        if expected_molecules is not None and len(rows) != expected_molecules:
            raise SubmissionValidationError(
                f"Expected exactly {expected_molecules} submission rows, got {len(rows)}."
            )
        if any(set(row.keys()) != set(KAGGLE_COLUMNS) for row in rows):
            raise SubmissionValidationError(
                f"Every row must have exactly the columns {KAGGLE_COLUMNS!r}."
            )
        molecule_ids = [str(row["molecule_id"]) for row in rows]
        if len(set(molecule_ids)) != len(molecule_ids):
            raise SubmissionValidationError("molecule_id values are not unique.")
        if any(not molecule_id.strip() for molecule_id in molecule_ids):
            raise SubmissionValidationError("Empty molecule_id values are not allowed.")
        per_row: list[list[str]] = []
        for row in rows:
            tokens = SubmissionExporter._split_smiles(row["smiles"])
            if not tokens:
                raise SubmissionValidationError(
                    "Every smiles cell must contain at least one SMILES."
                )
            if any(not token for token in tokens):
                raise SubmissionValidationError("Empty SMILES tokens are not allowed.")
            if any(token.lower() in {"nan", "none", "null"} for token in tokens):
                raise SubmissionValidationError("Null/NaN SMILES tokens are not allowed.")
            if len(tokens) > KAGGLE_TOP_K:
                raise SubmissionValidationError(
                    f"Each row may contain at most {KAGGLE_TOP_K} SMILES."
                )
            per_row.append(tokens)
        return {
            "rows": len(rows),
            "unique_molecule_ids": len(set(molecule_ids)),
            "predictions_per_row": [len(predictions) for predictions in per_row],
        }

    @staticmethod
    def _write_csv(target: Path, rows: Sequence[dict[str, str]]) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=KAGGLE_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)

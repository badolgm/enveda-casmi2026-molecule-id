"""Batch Top-25 SMILES inference over the Enveda CASMI 2026 test set.

Produces the official Kaggle ``submission.csv`` schema::

    molecule_id,predictions
    m_005e53,CCOC(=O)c1ccccc1 ...

On the competition test set this materialises exactly 400 rows — one per unique
``molecule_id`` — with each ``predictions`` cell holding the space-separated
Top-25 ranked canonical SMILES from the spectral entropy / modified-cosine
similarity engine.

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

LOGGER = logging.getLogger("core_engine.services.submission_exporter")

KAGGLE_COLUMNS = ["molecule_id", "predictions"]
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
    """Run one Top-k spectral-matching inference per test molecule and emit CSV.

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

        Each row has exactly the keys ``molecule_id`` and ``predictions``.
        Only the first recorded spectrum of a molecule is scored (test
        replicates collapse to a single submission row).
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
            spectrum = spectra[0]
            started = time.perf_counter()
            result = self._use_case.execute(
                PredictMoleculeRequest(
                    spectrum_id=spectrum.spectrum_id,
                    inline_spectrum=spectrum,
                    strategy=self._strategy,
                    top_k=self._top_k,
                )
            )
            latency_ms = (time.perf_counter() - started) * 1000.0
            predictions = self._format_predictions(result.candidates, self._top_k)
            rows.append({"molecule_id": molecule_id, "predictions": predictions})
            if self._verbose:
                LOGGER.info(
                    "[submission] %d/%d %s | %d spectra | %d preds | %.1f ms",
                    index,
                    total,
                    molecule_id,
                    len(spectra),
                    len(result.candidates),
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
    # Formatting & verification
    # ------------------------------------------------------------------ #
    @staticmethod
    def _format_predictions(candidates: Sequence[CandidateMolecule], top_k: int) -> str:
        return " ".join(candidate.canonical_smiles for candidate in candidates[:top_k])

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
        molecule_ids = [row["molecule_id"] for row in rows]
        if len(set(molecule_ids)) != len(molecule_ids):
            raise SubmissionValidationError("molecule_id values are not unique.")
        if any(not molecule_id for molecule_id in molecule_ids):
            raise SubmissionValidationError("Empty molecule_id values are not allowed.")
        per_row = [row["predictions"].split() for row in rows]
        if any(not predictions for predictions in per_row):
            raise SubmissionValidationError(
                "Every predictions cell must contain at least one SMILES."
            )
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

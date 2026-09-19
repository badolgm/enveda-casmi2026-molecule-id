from __future__ import annotations

import time
from dataclasses import dataclass

from core_engine.application.ports.model import SubmissionExporterPort
from core_engine.application.ports.repository import SpectrumRepositoryPort
from core_engine.application.use_cases.predict_molecule import PredictMoleculeUseCase


@dataclass(frozen=True)
class GenerateSubmissionRequest:
    output_path: str
    strategy: str | None = None
    top_k: int = 25


@dataclass
class GenerateSubmissionResult:
    output_path: str
    spectra_processed: int
    latency_ms: float


class GenerateSubmissionUseCase:
    """Batch-run the predict pipeline over every stored spectrum and export rows."""

    def __init__(
        self,
        spectrum_repository: SpectrumRepositoryPort,
        predict_use_case: PredictMoleculeUseCase,
        exporter: SubmissionExporterPort,
    ) -> None:
        self._spectrum_repository = spectrum_repository
        self._predict_use_case = predict_use_case
        self._exporter = exporter

    def execute(self, request: GenerateSubmissionRequest) -> GenerateSubmissionResult:
        started = time.perf_counter()
        spectra = self._spectrum_repository.list_all()
        rows: list[dict] = []
        for spectrum in spectra:
            result = self._predict_use_case.execute(
                PredictMoleculeUseCase.build_request(
                    spectrum.spectrum_id,
                    strategy=request.strategy,
                    top_k=request.top_k,
                )
            )
            for rank, candidate in enumerate(result.candidates, start=1):
                rows.append(
                    {
                        "spectrum_id": spectrum.spectrum_id,
                        "precursor_mz": spectrum.precursor_mz,
                        "adduct": spectrum.adduct.name,
                        "rank": rank,
                        "smiles": candidate.canonical_smiles,
                        "formula": candidate.formula,
                        "exact_mass": candidate.exact_mass,
                        "inchikey": candidate.inchikey,
                        "score": candidate.score,
                    }
                )
        self._exporter.export(rows, request.output_path)
        latency_ms = (time.perf_counter() - started) * 1000.0
        return GenerateSubmissionResult(
            output_path=request.output_path,
            spectra_processed=len(spectra),
            latency_ms=round(latency_ms, 3),
        )

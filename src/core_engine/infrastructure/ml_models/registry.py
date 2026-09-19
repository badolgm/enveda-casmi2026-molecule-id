from __future__ import annotations

from pathlib import Path

from core_engine.application.ports.model import MolecularModelPort
from core_engine.application.ports.repository import (
    CandidateRepositoryPort,
    SpectrumRepositoryPort,
)
from core_engine.infrastructure.chemoinformatics.rdkit_adapter import RDKitAdapter
from core_engine.infrastructure.ml_models.class1_retrieval import Class1RetrievalStrategy
from core_engine.infrastructure.ml_models.class1_spectral_matching import SpectralMatchingStrategy
from core_engine.infrastructure.ml_models.class2_library import Class2LibraryStrategy
from core_engine.infrastructure.ml_models.class3_generative import Class3GenerativeStrategy


def build_strategy_registry(
    candidate_repository: CandidateRepositoryPort,
    *,
    tolerance_ppm: float = 10.0,
    score_decay: float = 1.0,
    chemoinformatics: RDKitAdapter | None = None,
    spectral_reference_repository: SpectrumRepositoryPort | None = None,
    spectral_train_parquet: str | Path | None = None,
    spectral_match_ppm: float = 10.0,
    spectral_precursor_ppm: float = 20.0,
    spectral_max_reference_rows: int = 5000,
) -> dict[str, MolecularModelPort]:
    """Assemble the wireable prediction strategies keyed by stable name."""
    spectral = SpectralMatchingStrategy(
        reference_repository=spectral_reference_repository,
        parquet_path=spectral_train_parquet,
        match_tolerance_ppm=spectral_match_ppm,
        precursor_tolerance_ppm=spectral_precursor_ppm,
        max_reference_rows=spectral_max_reference_rows,
    )
    return {
        Class1RetrievalStrategy.name: Class1RetrievalStrategy(
            candidate_repository,
            tolerance_ppm=tolerance_ppm,
            score_decay=score_decay,
        ),
        SpectralMatchingStrategy.name: spectral,
        Class2LibraryStrategy.name: Class2LibraryStrategy(
            chemoinformatics=chemoinformatics,
            candidate_repository=candidate_repository,
            spectral_model=spectral,
            precursor_tolerance_ppm=spectral_precursor_ppm,
        ),
        Class3GenerativeStrategy.name: Class3GenerativeStrategy(
            chemoinformatics=chemoinformatics,
            candidate_repository=candidate_repository,
            spectral_model=spectral,
        ),
    }

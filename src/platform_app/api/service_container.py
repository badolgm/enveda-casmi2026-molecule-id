from __future__ import annotations

from functools import lru_cache

from config.settings import Settings, settings
from core_engine.application.use_cases.predict_molecule import PredictMoleculeUseCase
from core_engine.infrastructure.chemoinformatics.rdkit_adapter import RDKitAdapter
from core_engine.infrastructure.data_sources.in_memory_repositories import (
    InMemoryCandidateRepository,
    InMemorySpectrumRepository,
)
from core_engine.infrastructure.ml_models.registry import build_strategy_registry


class ServiceContainer:
    """Composition root wiring adapters into use cases for the API and dashboard."""

    def __init__(self, app_settings: Settings | None = None) -> None:
        self.settings = app_settings or settings
        self.candidate_repository = InMemoryCandidateRepository()
        self.spectrum_repository = InMemorySpectrumRepository()
        train_parquet = self.settings.data.train_parquet
        spectral_parquet = train_parquet if train_parquet.is_file() else None
        self.rdkit = RDKitAdapter(
            mol_dir=self.settings.data.processed_dir,
            draw_width=480,
            draw_height=360,
        )
        self.strategies = build_strategy_registry(
            self.candidate_repository,
            tolerance_ppm=self.settings.engine.mz_tolerance_ppm,
            score_decay=self.settings.engine.candidate_score_decay,
            chemoinformatics=self.rdkit,
            spectral_reference_repository=self.spectrum_repository,
            spectral_train_parquet=spectral_parquet,
            spectral_match_ppm=self.settings.engine.mz_tolerance_ppm,
        )
        self.predict_use_case = PredictMoleculeUseCase(
            spectrum_repository=self.spectrum_repository,
            model_ports=self.strategies,
            default_strategy=self.settings.engine.default_strategy,
        )


@lru_cache(maxsize=1)
def get_container() -> ServiceContainer:
    """Return the process-wide, lazily built composition root."""
    return ServiceContainer()

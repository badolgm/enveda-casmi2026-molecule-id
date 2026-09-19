from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class ApiSettings(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000
    debug: bool = False
    allowed_origins: list[str] = Field(default_factory=lambda: ["*"])


class EngineSettings(BaseModel):
    default_strategy: str = "class1-retrieval"
    top_k: int = 25
    mz_tolerance_ppm: int = 10
    default_adduct: str = "[M+H]+"
    candidate_score_decay: float = 1.0


class DataPaths(BaseModel):
    root: Path = PROJECT_ROOT / "data"

    @property
    def raw_dir(self) -> Path:
        return self.root / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.root / "processed"

    @property
    def raw_dataset_dir(self) -> Path:
        return self.raw_dir / "enveda-CASMI26-molecule-id-mass-spectra"

    @property
    def train_parquet(self) -> Path:
        return self.raw_dataset_dir / "train.parquet"

    @property
    def test_parquet(self) -> Path:
        return self.raw_dataset_dir / "test.parquet"

    @property
    def sample_submission_csv(self) -> Path:
        return self.raw_dataset_dir / "sample_submission.csv"

    @property
    def spectra_parquet(self) -> Path:
        return self.raw_dir / "spectra.parquet"

    @property
    def candidates_parquet(self) -> Path:
        return self.raw_dir / "candidates.parquet"

    @property
    def submission_parquet(self) -> Path:
        return self.processed_dir / "submission.parquet"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="MOLID_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Enveda CASMI 2026 Molecule ID"
    app_version: str = "0.1.0"
    environment: Literal["dev", "test", "staging", "prod"] = "dev"
    log_level: str = "INFO"

    api: ApiSettings = ApiSettings()
    engine: EngineSettings = EngineSettings()
    data: DataPaths = DataPaths()

    def is_prod(self) -> bool:
        return self.environment == "prod"


settings = Settings()

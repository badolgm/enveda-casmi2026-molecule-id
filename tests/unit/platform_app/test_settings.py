from __future__ import annotations

from config.settings import PROJECT_ROOT, Settings


def test_default_settings_resolve_project_paths() -> None:
    settings = Settings()
    assert settings.data.root == PROJECT_ROOT / "data"
    assert settings.data.raw_dir == PROJECT_ROOT / "data" / "raw"
    assert settings.data.processed_dir == PROJECT_ROOT / "data" / "processed"


def test_env_prefix_overrides_engine() -> None:
    settings = Settings(_env_file=None, engine={"default_strategy": "class2-library"})
    assert settings.engine.default_strategy == "class2-library"


def test_default_adduct_is_protonated() -> None:
    assert Settings().engine.default_adduct == "[M+H]+"


def test_data_paths_create_parquet_targets() -> None:
    settings = Settings()
    assert settings.data.spectra_parquet.name == "spectra.parquet"
    assert settings.data.submission_parquet.name == "submission.parquet"

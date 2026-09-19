from __future__ import annotations

import pytest

from config.settings import settings
from core_engine.infrastructure.data_sources.parquet_spectrum_repository import (
    DatasetNotFoundError,
    ParquetSpectrumRepository,
    SpectrumParsingError,
)

train_path = settings.data.train_parquet
test_path = settings.data.test_parquet

pytestmark = pytest.mark.skipif(
    not train_path.is_file() or not test_path.is_file(),
    reason="CASMI raw dataset directory not present",
)


@pytest.fixture()
def train_repository() -> ParquetSpectrumRepository:
    return ParquetSpectrumRepository(train_path)


@pytest.fixture()
def test_repository() -> ParquetSpectrumRepository:
    return ParquetSpectrumRepository(test_path)


def test_missing_directory_raises_informative_error() -> None:
    with pytest.raises(DatasetNotFoundError, match="not found"):
        ParquetSpectrumRepository("data/raw/does-not-exist/spectra.parquet")


def test_schema_aware_dataset_flags(train_repository, test_repository) -> None:
    assert train_repository.has_structure is True
    assert test_repository.has_structure is False
    assert train_repository.dataset_name == "train"
    assert test_repository.dataset_name == "test"


def test_train_molecule_ids_are_inchikeys(train_repository) -> None:
    molecule_ids = train_repository.list_molecule_ids(limit=20)
    assert len(molecule_ids) == 20
    assert all(len(molecule_id) == 27 for molecule_id in molecule_ids)


def test_test_molecule_ids_are_real_ids(test_repository) -> None:
    molecule_ids = test_repository.list_molecule_ids(limit=30)
    assert len(molecule_ids) >= 1
    assert all(molecule_id.startswith("m_") for molecule_id in molecule_ids)


def test_get_spectra_by_molecule_streams_train_rows(train_repository) -> None:
    molecule_id = train_repository.list_molecule_ids(limit=1)[0]
    spectra = train_repository.get_spectra_by_molecule(molecule_id)
    assert len(spectra) >= 1
    spectrum = spectra[0]
    assert spectrum.precursor_mz > 0
    assert len(spectrum.peaks) >= 1
    assert spectrum.metadata["normalized_smiles"]
    assert spectrum.metadata.get("ionization_mode") in ("positive", "negative")


def test_get_spectrum_by_id_only_on_test(test_repository) -> None:
    spectrum_id = test_repository.list_molecule_ids(limit=1)
    spectrum = test_repository.get_by_id(
        test_repository.get_spectra_by_molecule(spectrum_id[0])[0].spectrum_id
    )
    assert spectrum.spectrum_id.startswith("s_")


def test_search_by_smiles_fragment(train_repository) -> None:
    matches = train_repository.search_molecules("c1ccccc1", limit=5)
    assert len(matches) >= 1
    assert "normalized_smiles" in matches[0]


def test_search_without_hits_returns_empty(train_repository) -> None:
    assert train_repository.search_molecules("zzzznomatchqqq", limit=10) == []


def test_train_has_no_spectrum_id_getter_error(train_repository) -> None:
    with pytest.raises(SpectrumParsingError, match="spectrum_id"):
        train_repository.get_by_id("anything")

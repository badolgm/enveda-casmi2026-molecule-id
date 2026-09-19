from __future__ import annotations

from pathlib import Path

import polars as pl

from core_engine.application.ports.repository import (
    SpectrumNotFoundError,
    SpectrumRepositoryPort,
)
from core_engine.domain.models.adduct import get_adduct
from core_engine.domain.models.spectrum import MSSpectrum, Peak

_MZ_COLUMN = "ms2_mzs"
_INTENSITY_COLUMN = "ms2_normalized_intensities"


class DatasetNotFoundError(FileNotFoundError):
    """Raised when a requested CASMI dataset cannot be located on disk."""


class SpectrumParsingError(ValueError):
    """Raised when a stored spectrum row cannot be mapped to an MSSpectrum."""


class ParquetSpectrumRepository(SpectrumRepositoryPort):
    """Streams MS/MS spectra and molecule metadata from CASMI Parquet datasets.

    Both competition datasets are consumed through Polars lazy frames
    (``pl.scan_parquet``). Molecule-level queries use a predicate pushdown and
    ``.filter(...).collect()`` so that only the requested molecule's rows are
    ever materialized in memory — the full 2.5M-row train file is never loaded.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        adduct_column: str = "adduct",
        precursor_column: str = "precursor_mz",
    ) -> None:
        self._path = Path(path)
        self._adduct_column = adduct_column
        self._precursor_column = precursor_column
        if not self._path.is_file():
            raise DatasetNotFoundError(
                f"CASMI dataset not found at '{self._path}'. "
                "Download the competition data into "
                "data/raw/enveda-CASMI26-molecule-id-mass-spectra/."
            )
        schema_names = set(self._scan().collect_schema().names())
        self._has_molecule_id = "molecule_id" in schema_names
        self._has_spectrum_id = "spectrum_id" in schema_names
        self._has_structure = "normalized_smiles" in schema_names
        self._has_inchikey = "inchikey" in schema_names

    @property
    def dataset_name(self) -> str:
        """Stem of the underlying Parquet file, e.g. ``train``."""
        return self._path.stem

    @property
    def has_structure(self) -> bool:
        """True when the dataset carries a ``normalized_smiles`` column."""
        return self._has_structure

    def _scan(self) -> pl.LazyFrame:
        """Return a lightweight lazy scan; no data is loaded until collected."""
        return pl.scan_parquet(self._path)

    def list_molecule_ids(self, limit: int | None = None) -> list[str]:
        """Unique molecule identifiers for the dataset selector.

        Train has no explicit molecule ids, so the InChIKey is used as the
        stable public molecule identifier.
        """
        if self._has_molecule_id:
            column = "molecule_id"
        elif self._has_inchikey:
            column = "inchikey"
        else:
            raise SpectrumParsingError(
                f"Dataset '{self.dataset_name}' exposes no molecule identifier column."
            )
        query = self._scan().select(pl.col(column)).unique().sort(column)
        if limit is not None:
            query = query.head(limit)
        return query.collect().to_series().to_list()

    def search_molecules(self, query: str, limit: int = 50) -> list[dict]:
        """Search molecule metadata (InChIKey or SMILES substring) via predicate pushdown.

        Only the small metadata columns are materialized; MS/MS arrays are never
        loaded for the candidate list.
        """
        available = [
            column
            for column in ("inchikey", "normalized_smiles", "molecular_formula")
            if column in set(self._scan().collect_schema().names())
        ]
        if not available:
            raise SpectrumParsingError(
                f"Dataset '{self.dataset_name}' has no searchable molecule metadata."
            )
        scan = self._scan().select(available)
        pattern = query.strip().lower()
        if pattern:
            predicate = None
            for column in available:
                term = pl.col(column).str.to_lowercase().str.contains(pattern, literal=True)
                predicate = term if predicate is None else predicate | term
            scan = scan.filter(predicate)
        return scan.unique().head(max(limit, 1)).collect().to_dicts()

    def get_spectra_by_molecule(self, molecule_id: str) -> list[MSSpectrum]:
        """Return every recorded spectrum for one molecule, streamed row-by-row."""
        if self._has_molecule_id:
            identifier = pl.col("molecule_id")
        elif self._has_inchikey:
            identifier = pl.col("inchikey")
        else:
            raise SpectrumParsingError(
                f"Dataset '{self.dataset_name}' exposes no molecule identifier column."
            )
        rows = self._scan().filter(identifier == molecule_id).collect().iter_rows(named=True)
        return [self._to_spectrum(row, fallback_index=index) for index, row in enumerate(rows)]

    def get_by_id(self, spectrum_id: str) -> MSSpectrum:
        """Fetch a single spectrum by ``spectrum_id`` (available in the test set)."""
        if not self._has_spectrum_id:
            raise SpectrumParsingError(
                f"Dataset '{self.dataset_name}' has no 'spectrum_id' column; "
                f"select a molecule instead (see get_spectra_by_molecule)."
            )
        rows = self._scan().filter(pl.col("spectrum_id") == spectrum_id).collect()
        if rows.is_empty():
            raise SpectrumNotFoundError(f"Spectrum '{spectrum_id}' not found in {self._path}")
        return self._to_spectrum(rows.row(0, named=True), fallback_index=0)

    def list_all(self) -> list[MSSpectrum]:
        """Materialize every spectrum.

        Intended for small datasets and notebook demos only; prefer
        ``get_spectra_by_molecule`` for the 2.5M-row train set to keep memory
        usage proportional to a single molecule.
        """
        return [
            self._to_spectrum(row, fallback_index=index)
            for index, row in enumerate(self._scan().collect().iter_rows(named=True))
        ]

    def _to_spectrum(self, row: dict, *, fallback_index: int) -> MSSpectrum:
        mzs = list(row.get(_MZ_COLUMN) or [])
        intensities = list(row.get(_INTENSITY_COLUMN) or [])
        if len(mzs) != len(intensities):
            raise SpectrumParsingError(
                f"Spectrum row has {len(mzs)} m/z values but {len(intensities)} "
                f"intensities; malformed row for '{self.dataset_name}'."
            )
        peaks = sorted(
            (
                Peak(mz=float(mz), intensity=float(intensity))
                for mz, intensity in zip(mzs, intensities)
            ),
            key=lambda peak: peak.mz,
        )
        precursor_mz = row.get(self._precursor_column)
        if precursor_mz is None:
            raise SpectrumParsingError(
                f"Spectrum row is missing '{self._precursor_column}' in '{self.dataset_name}'."
            )
        adduct_name = row.get(self._adduct_column) or "[M+H]+"
        spectrum_id = row.get("spectrum_id") or f"{self.dataset_name}#{fallback_index}"
        return MSSpectrum(
            spectrum_id=str(spectrum_id),
            precursor_mz=float(precursor_mz),
            peaks=tuple(peaks),
            adduct=get_adduct(str(adduct_name)),
            metadata=self._build_metadata(row),
        )

    def _build_metadata(self, row: dict) -> dict:
        informative_keys = (
            "molecule_id",
            "inchikey",
            "inchikey14",
            "normalized_smiles",
            "molecular_formula",
            "ionization_mode",
            "instrument_type",
            "collision_energy_ev",
            "collision_energy_orig",
            "collision_energy_orig_units",
            "precursor_error_ppm",
            "num_peaks",
            "base_peak_intensity",
            "ingest_lib",
            "adduct_orig",
        )
        return {key: value for key in informative_keys if (value := row.get(key)) is not None}

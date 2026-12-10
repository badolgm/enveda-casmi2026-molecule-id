from __future__ import annotations

from pathlib import Path
from typing import Any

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


def _read_parquet_rows(
    path: Path,
    *,
    columns: list[str] | None = None,
    filters: list[tuple[str, str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Read parquet rows via pyarrow (preferred) with pandas fallback."""
    try:
        import pyarrow.parquet as pq

        table = pq.read_table(path, columns=columns, filters=filters)
        return table.to_pylist()
    except Exception:
        import pandas as pd

        df = pd.read_parquet(path, columns=columns)
        if filters:
            # only simple equality filters used here
            for col_name, op, value in filters:
                if op == "==":
                    df = df[df[col_name] == value]
                else:
                    raise ValueError(f"Unsupported filter op: {op}")
        return df.to_dict(orient="records")


def _read_schema_names(path: Path) -> set[str]:
    try:
        import pyarrow.parquet as pq

        return set(pq.read_schema(path).names)
    except Exception:
        import pandas as pd

        df = pd.read_parquet(path, columns=None)
        return set(df.columns)


class ParquetSpectrumRepository(SpectrumRepositoryPort):
    """Streams MS/MS spectra and molecule metadata from CASMI Parquet datasets.

    Uses pyarrow (available in Kaggle offline) for column/row-filtered reads so
    only requested rows/columns are materialized.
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
        schema_names = _read_schema_names(self._path)
        self._has_molecule_id = "molecule_id" in schema_names
        self._has_spectrum_id = "spectrum_id" in schema_names
        self._has_structure = "normalized_smiles" in schema_names
        self._has_inchikey = "inchikey" in schema_names
        self._schema_names = schema_names

    @property
    def dataset_name(self) -> str:
        """Stem of the underlying Parquet file, e.g. ``train``."""
        return self._path.stem

    @property
    def has_structure(self) -> bool:
        """True when the dataset carries a ``normalized_smiles`` column."""
        return self._has_structure

    def list_molecule_ids(self, limit: int | None = None) -> list[str]:
        """Unique molecule identifiers for the dataset selector."""
        if self._has_molecule_id:
            column = "molecule_id"
        elif self._has_inchikey:
            column = "inchikey"
        else:
            raise SpectrumParsingError(
                f"Dataset '{self.dataset_name}' exposes no molecule identifier column."
            )
        rows = _read_parquet_rows(self._path, columns=[column])
        values = sorted({str(row[column]) for row in rows if row.get(column) is not None})
        if limit is not None:
            values = values[:limit]
        return values

    def search_molecules(self, query: str, limit: int = 50) -> list[dict]:
        """Search molecule metadata (InChIKey or SMILES substring)."""
        available = [
            column
            for column in ("inchikey", "normalized_smiles", "molecular_formula")
            if column in self._schema_names
        ]
        if not available:
            raise SpectrumParsingError(
                f"Dataset '{self.dataset_name}' has no searchable molecule metadata."
            )
        rows = _read_parquet_rows(self._path, columns=available)
        pattern = query.strip().lower()
        if pattern:
            filtered = []
            for row in rows:
                hay = " ".join(str(row.get(col) or "").lower() for col in available)
                if pattern in hay:
                    filtered.append(row)
            rows = filtered
        # unique by full row content
        seen: set[tuple] = set()
        unique_rows: list[dict] = []
        for row in rows:
            key = tuple(row.get(col) for col in available)
            if key in seen:
                continue
            seen.add(key)
            unique_rows.append(row)
            if len(unique_rows) >= max(limit, 1):
                break
        return unique_rows

    def get_spectra_by_molecule(self, molecule_id: str) -> list[MSSpectrum]:
        """Return every recorded spectrum for one molecule."""
        if self._has_molecule_id:
            id_column = "molecule_id"
        elif self._has_inchikey:
            id_column = "inchikey"
        else:
            raise SpectrumParsingError(
                f"Dataset '{self.dataset_name}' exposes no molecule identifier column."
            )
        rows = _read_parquet_rows(self._path, filters=[(id_column, "==", molecule_id)])
        return [self._to_spectrum(row, fallback_index=index) for index, row in enumerate(rows)]

    def get_by_id(self, spectrum_id: str) -> MSSpectrum:
        """Fetch a single spectrum by ``spectrum_id`` (available in the test set)."""
        if not self._has_spectrum_id:
            raise SpectrumParsingError(
                f"Dataset '{self.dataset_name}' has no 'spectrum_id' column; "
                f"select a molecule instead (see get_spectra_by_molecule)."
            )
        rows = _read_parquet_rows(self._path, filters=[("spectrum_id", "==", spectrum_id)])
        if not rows:
            raise SpectrumNotFoundError(f"Spectrum '{spectrum_id}' not found in {self._path}")
        return self._to_spectrum(rows[0], fallback_index=0)

    def list_all(self) -> list[MSSpectrum]:
        """Materialize every spectrum (small datasets / demos only)."""
        rows = _read_parquet_rows(self._path)
        return [self._to_spectrum(row, fallback_index=index) for index, row in enumerate(rows)]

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

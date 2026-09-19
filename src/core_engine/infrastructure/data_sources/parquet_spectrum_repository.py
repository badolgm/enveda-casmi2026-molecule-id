from __future__ import annotations

from pathlib import Path

import polars as pl

from core_engine.application.ports.repository import (
    SpectrumNotFoundError,
    SpectrumRepositoryPort,
)
from core_engine.domain.models.adduct import get_adduct
from core_engine.domain.models.spectrum import MSSpectrum, Peak


class ParquetSpectrumRepository(SpectrumRepositoryPort):
    """Reads MS/MS spectra from a Parquet dataset via Polars.

    Expected columns: ``spectrum_id``, ``precursor_mz``, ``adduct`` and a list
    column ``peaks`` holding ``{mz, intensity}`` structs per spectrum.
    """

    _PEAKS_COLUMN = "peaks"

    def __init__(
        self,
        path: str | Path,
        *,
        id_column: str = "spectrum_id",
        precursor_column: str = "precursor_mz",
        adduct_column: str = "adduct",
    ) -> None:
        self._path = Path(path)
        self._id_column = id_column
        self._precursor_column = precursor_column
        self._adduct_column = adduct_column
        self._frame: pl.DataFrame | None = None

    def _load(self) -> pl.DataFrame:
        if self._frame is None:
            self._frame = pl.read_parquet(self._path)
        return self._frame

    def get_by_id(self, spectrum_id: str) -> MSSpectrum:
        frame = self._load()
        match = frame.filter(pl.col(self._id_column) == spectrum_id)
        if match.is_empty():
            raise SpectrumNotFoundError(f"Spectrum '{spectrum_id}' not found in {self._path}")
        return self._to_spectrum(match.row(0, named=True))

    def list_all(self) -> list[MSSpectrum]:
        frame = self._load()
        return [self._to_spectrum(row) for row in frame.iter_rows(named=True)]

    def _to_spectrum(self, row: dict) -> MSSpectrum:
        raw_peaks = row[self._PEAKS_COLUMN]
        peaks: list[Peak] = []
        for item in raw_peaks or []:
            if isinstance(item, dict):
                peaks.append(Peak(mz=float(item["mz"]), intensity=float(item["intensity"])))
            else:
                peaks.append(Peak(mz=float(item[0]), intensity=float(item[1])))
        peaks.sort(key=lambda peak: peak.mz)
        return MSSpectrum(
            spectrum_id=str(row[self._id_column]),
            precursor_mz=float(row[self._precursor_column]),
            peaks=tuple(peaks),
            adduct=get_adduct(str(row.get(self._adduct_column, "[M+H]+"))),
        )

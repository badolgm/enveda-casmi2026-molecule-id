from __future__ import annotations

import math
from pathlib import Path
from typing import Literal, NamedTuple

from core_engine.application.ports.model import MolecularModelPort
from core_engine.application.ports.repository import SpectrumRepositoryPort
from core_engine.domain.models.candidate import CandidateMolecule
from core_engine.domain.models.spectrum import MSSpectrum, Peak
from core_engine.domain.services.candidate_ranking import inchikey14, rank_deduped_candidates
from core_engine.domain.services.spectral_entropy import entropy_similarity
from core_engine.domain.services.mz_matching import pair_up_peaks
from core_engine.infrastructure.chemoinformatics.rdkit_adapter import (
    RDKitAdapter,
    RdkitUnavailableError,
)

_MZ_COLUMN = "ms2_mzs"
_INTENSITY_COLUMN = "ms2_normalized_intensities"
_PRECURSOR_COLUMN = "precursor_mz"

_STRUCTURE_COLUMNS = (
    "normalized_smiles",
    "molecular_formula",
    "inchikey",
    "inchikey14",
)

SimilarityMetric = Literal["entropy", "cosine"]


class _ReferenceSpectrum(NamedTuple):
    """Lightweight reference entry: MS/MS arrays plus structure metadata."""

    mzs: list[float]
    intensities: list[float]
    precursor_mz: float
    smiles: str
    formula: str
    inchikey: str | None
    inchikey14: str | None
    source: str


class SpectralMatchingStrategy(MolecularModelPort):
    """CASMI Class 1 spectral similarity search against a reference dataset.

    The active spectrum's m/z-intensity arrays are compared against reference
    spectra (streamed lazily from ``train.parquet`` when available, otherwise
    from an injected repository) using spectral-entropy or modified-cosine
    similarity. Scores are normalized to ``[0, 1]``: the library similarity is
    multiplied by a Gaussian precursor-mass-agreement factor, then candidates
    are deduplicated per structure and ranked best-first.
    """

    name = "spectral-matching"

    def __init__(
        self,
        reference_repository: SpectrumRepositoryPort | None = None,
        parquet_path: str | Path | None = None,
        *,
        precursor_tolerance_ppm: float = 20.0,
        match_tolerance_ppm: float = 10.0,
        similarity_metric: SimilarityMetric = "entropy",
        max_reference_rows: int = 5000,
    ) -> None:
        self._reference_repository = reference_repository
        self._parquet_path = Path(parquet_path) if parquet_path else None
        self._precursor_tolerance_ppm = precursor_tolerance_ppm
        self._match_tolerance_ppm = match_tolerance_ppm
        if similarity_metric not in ("entropy", "cosine"):
            raise ValueError(
                f"similarity_metric must be 'entropy' or 'cosine', got {similarity_metric!r}"
            )
        self._similarity_metric = similarity_metric
        self._max_reference_rows = max_reference_rows
        self._rdkit: RDKitAdapter | None = None
        self._predict_cache: dict[tuple[str, int], list[CandidateMolecule]] = {}

    # ------------------------------------------------------------------ API

    def predict(self, spectrum: MSSpectrum, top_k: int) -> list[CandidateMolecule]:
        key = (spectrum.spectrum_id, top_k) if spectrum.spectrum_id else None
        if key is not None:
            cached = self._predict_cache.get(key)
            if cached is not None:
                return list(cached)
        result = self._predict(spectrum, top_k)
        if key is not None:
            self._predict_cache[key] = list(result)
        return result

    def _predict(self, spectrum: MSSpectrum, top_k: int) -> list[CandidateMolecule]:
        query_peaks = list(spectrum.normalized_peaks())
        if not query_peaks:
            return []
        references = self._collect_references(spectrum)
        scored = [self._score(spectrum, query_peaks, reference) for reference in references]
        ranked: list[tuple[float, _ReferenceSpectrum]] = sorted(
            zip(scored, references), key=lambda item: item[0], reverse=True
        )
        candidates = self._ranked_candidates(ranked, top_k=None)
        return rank_deduped_candidates(
            candidates,
            precursor_mz=spectrum.precursor_mz,
            adduct=spectrum.adduct,
        )[:top_k]

    # ------------------------------------------------------------ reference

    def _collect_references(self, spectrum: MSSpectrum) -> list[_ReferenceSpectrum]:
        low = spectrum.precursor_mz * (1.0 - self._precursor_tolerance_ppm * 1e-6)
        high = spectrum.precursor_mz * (1.0 + self._precursor_tolerance_ppm * 1e-6)
        references: list[_ReferenceSpectrum] = []
        references.extend(self._parquet_references(low, high))
        references.extend(self._repository_references(low, high))
        return references[: self._max_reference_rows]

    def _parquet_references(self, low: float, high: float) -> list[_ReferenceSpectrum]:
        if self._parquet_path is None or not self._parquet_path.is_file():
            return []
        try:
            schema_names = self._parquet_schema_names(self._parquet_path)
        except Exception:
            return []
        if _MZ_COLUMN not in schema_names or _INTENSITY_COLUMN not in schema_names:
            return []
        columns = [_MZ_COLUMN, _INTENSITY_COLUMN, _PRECURSOR_COLUMN]
        structure_columns = [column for column in _STRUCTURE_COLUMNS if column in schema_names]
        columns.extend(structure_columns)
        rows = self._read_parquet_rows(
            self._parquet_path,
            columns=columns,
            precursor_low=low,
            precursor_high=high,
        )
        return [
            self._to_reference(row, source="train-reference")
            for row in rows
            if self._reference_usable(row)
        ]

    @staticmethod
    def _parquet_schema_names(path: Path) -> set[str]:
        try:
            import pyarrow.parquet as pq

            return set(pq.read_schema(path).names)
        except Exception:
            import pandas as pd

            return set(pd.read_parquet(path).columns)

    @staticmethod
    def _read_parquet_rows(
        path: Path,
        *,
        columns: list[str],
        precursor_low: float,
        precursor_high: float,
    ) -> list[dict]:
        try:
            import pyarrow.dataset as ds

            dataset = ds.dataset(path, format="parquet")
            table = dataset.to_table(
                columns=columns,
                filter=(ds.field(_PRECURSOR_COLUMN) >= precursor_low)
                & (ds.field(_PRECURSOR_COLUMN) <= precursor_high),
            )
            return table.to_pylist()
        except Exception:
            import pandas as pd

            df = pd.read_parquet(path, columns=columns)
            df = df[
                (df[_PRECURSOR_COLUMN] >= precursor_low) & (df[_PRECURSOR_COLUMN] <= precursor_high)
            ]
            return df.to_dict(orient="records")

    def _repository_references(self, low: float, high: float) -> list[_ReferenceSpectrum]:
        if self._reference_repository is None:
            return []
        references: list[_ReferenceSpectrum] = []
        for spectrum in self._reference_repository.list_all():
            if not (low <= spectrum.precursor_mz <= high):
                continue
            metadata = spectrum.metadata
            references.append(
                _ReferenceSpectrum(
                    mzs=[peak.mz for peak in spectrum.peaks],
                    intensities=[peak.intensity for peak in spectrum.peaks],
                    precursor_mz=spectrum.precursor_mz,
                    smiles=str(metadata.get("normalized_smiles") or ""),
                    formula=str(metadata.get("molecular_formula") or ""),
                    inchikey=_nullable(metadata.get("inchikey")),
                    inchikey14=_nullable(metadata.get("inchikey14")),
                    source="mock-reference",
                )
            )
        return references

    @staticmethod
    def _reference_usable(row: dict) -> bool:
        mzs = row.get(_MZ_COLUMN)
        intensities = row.get(_INTENSITY_COLUMN)
        precursor = row.get(_PRECURSOR_COLUMN)
        if not mzs or not intensities or len(mzs) != len(intensities):
            return False
        try:
            return float(precursor) > 0
        except (TypeError, ValueError):
            return False

    @staticmethod
    def _to_reference(row: dict, *, source: str) -> _ReferenceSpectrum:
        return _ReferenceSpectrum(
            mzs=[float(mz) for mz in row[_MZ_COLUMN]],
            intensities=[float(intensity) for intensity in row[_INTENSITY_COLUMN]],
            precursor_mz=float(row[_PRECURSOR_COLUMN]),
            smiles=str(row.get("normalized_smiles") or ""),
            formula=str(row.get("molecular_formula") or ""),
            inchikey=_nullable(row.get("inchikey")),
            inchikey14=_nullable(row.get("inchikey14")),
            source=source,
        )

    # --------------------------------------------------------------- scoring

    def _score(
        self,
        spectrum: MSSpectrum,
        query_peaks: list[Peak],
        reference: _ReferenceSpectrum,
    ) -> float:
        reference_peaks = [
            Peak(mz=mz, intensity=intensity)
            for mz, intensity in zip(reference.mzs, reference.intensities)
            if intensity > 0
        ]
        if not reference_peaks:
            return 0.0
        if self._similarity_metric == "cosine":
            similarity = self._modified_cosine(
                query_peaks,
                reference_peaks,
                tolerance_ppm=self._match_tolerance_ppm,
            )
        else:
            similarity = entropy_similarity(
                reference_peaks,
                query_peaks,
                tolerance_ppm=self._match_tolerance_ppm,
            )
        mass_factor = self._precursor_mass_factor(spectrum.precursor_mz, reference.precursor_mz)
        return min(max(similarity * mass_factor, 0.0), 1.0)

    def _precursor_mass_factor(self, query_precursor: float, reference_precursor: float) -> float:
        if query_precursor <= 0:
            return 0.0
        error_ppm = abs(reference_precursor - query_precursor) / query_precursor * 1e6
        normalized = error_ppm / self._match_tolerance_ppm
        return math.exp(-(normalized * normalized))

    @staticmethod
    def _modified_cosine(
        query: list[Peak],
        reference: list[Peak],
        *,
        tolerance_ppm: float,
    ) -> float:
        paired = pair_up_peaks(
            query,
            reference,
            tolerance_ppm=tolerance_ppm,
        )
        if not paired:
            return 0.0
        query_values = {id(peak): math.sqrt(peak.intensity) for peak in query}
        reference_values = {id(peak): math.sqrt(peak.intensity) for peak in reference}
        dot = sum(
            query_values[id(query_peak)] * reference_values[id(reference_peak)]
            for query_peak, reference_peak in paired
        )
        query_norm = math.sqrt(sum(value * value for value in query_values.values()))
        reference_norm = math.sqrt(sum(value * value for value in reference_values.values()))
        if query_norm <= 0 or reference_norm <= 0:
            return 0.0
        return dot / (query_norm * reference_norm)

    # ------------------------------------------------------------- candidates

    def _ranked_candidates(
        self,
        ranked: list[tuple[float, _ReferenceSpectrum]],
        *,
        top_k: int | None,
    ) -> list[CandidateMolecule]:
        candidates: list[CandidateMolecule] = []
        seen: set[str] = set()
        for score, reference in ranked:
            if score <= 0.0:
                continue
            key = (
                inchikey14(reference.inchikey14)
                or inchikey14(reference.inchikey)
                or reference.smiles
            )
            if not key or key in seen:
                continue
            seen.add(key)
            candidates.append(self._to_candidate(reference, score))
            if top_k is not None and len(candidates) >= top_k:
                break
        return candidates

    def _to_candidate(self, reference: _ReferenceSpectrum, score: float) -> CandidateMolecule:
        formula = reference.formula
        exact_mass = 0.0
        if reference.smiles:
            try:
                formula = self._rdkit_adapter().formula(reference.smiles) or formula
                exact_mass = self._rdkit_adapter().exact_mass(reference.smiles)
            except (RdkitUnavailableError, ValueError):
                formula = reference.formula
                exact_mass = 0.0
        return CandidateMolecule(
            canonical_smiles=reference.smiles,
            formula=formula,
            exact_mass=round(exact_mass, 6),
            name=None,
            inchikey=reference.inchikey,
            source=reference.source,
            score=round(score, 6),
        )

    def _rdkit_adapter(self) -> RDKitAdapter:
        if self._rdkit is None:
            self._rdkit = RDKitAdapter(mol_dir=None)
        return self._rdkit


def _nullable(value) -> str | None:
    return str(value) if value not in (None, "") else None

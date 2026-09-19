from __future__ import annotations

from core_engine.application.ports.repository import SpectrumRepositoryPort
from core_engine.domain.models.adduct import get_adduct
from core_engine.domain.models.spectrum import MSSpectrum, Peak
from core_engine.infrastructure.ml_models.class1_spectral_matching import SpectralMatchingStrategy

CAFFEINE_INCHIKEY = "RYYVLZVUVIJVGH-UHFFFAOYSA-N"
CAFFEINE_INCHIKEY14 = "RYYVLZVUVIJVGH"

CAFFEINE_PEAKS = [
    (110.0713, 210.0),
    (138.0662, 750.0),
    (163.0395, 310.0),
    (195.0877, 999.0),
]

CLOSE_MATCH_PEAKS = [
    (110.0713, 190.0),
    (138.0662, 720.0),
    (195.0877, 999.0),
]

FAR_MATCH_PEAKS = [
    (85.0660, 300.0),
    (120.0807, 260.0),
    (148.0757, 540.0),
]


def _spectrum(
    spectrum_id: str,
    precursor_mz: float,
    peaks: list[tuple[float, float]],
    *,
    smiles: str,
    formula: str,
    inchikey: str,
    inchikey14: str,
) -> MSSpectrum:
    return MSSpectrum(
        spectrum_id=spectrum_id,
        precursor_mz=precursor_mz,
        peaks=tuple(Peak(mz=mz, intensity=intensity) for mz, intensity in peaks),
        adduct=get_adduct("[M+H]+"),
        metadata={
            "normalized_smiles": smiles,
            "molecular_formula": formula,
            "inchikey": inchikey,
            "inchikey14": inchikey14,
        },
    )


class _ReferenceRepository(SpectrumRepositoryPort):
    def __init__(self, spectra: list[MSSpectrum]) -> None:
        self._spectra = spectra

    def get_by_id(self, spectrum_id: str) -> MSSpectrum:
        return next(spectrum for spectrum in self._spectra if spectrum.spectrum_id == spectrum_id)

    def list_all(self) -> list[MSSpectrum]:
        return list(self._spectra)


def _references() -> list[MSSpectrum]:
    return [
        _spectrum(
            "ref_caffeine",
            195.0877,
            CAFFEINE_PEAKS,
            smiles="Cn1cnc2c1c(=O)n(C)c(=O)n2C",
            formula="C8H10N4O2",
            inchikey=CAFFEINE_INCHIKEY,
            inchikey14=CAFFEINE_INCHIKEY14,
        ),
        _spectrum(
            "ref_pseudo_caffeine",
            195.0880,
            CLOSE_MATCH_PEAKS,
            smiles="Cn1cnc2c1c(=O)n(C)c(=O)n2C",
            formula="C8H10N4O2",
            inchikey=CAFFEINE_INCHIKEY,
            inchikey14=CAFFEINE_INCHIKEY14,
        ),
        _spectrum(
            "ref_lidocaine",
            235.1805,
            FAR_MATCH_PEAKS,
            smiles="CCN(CC)C(=O)CNc1c(C)cccc1C",
            formula="C14H22N2O",
            inchikey="NNJVILVZKWQKEM-UHFFFAOYSA-N",
            inchikey14="NNJVILVZKWQKEM",
        ),
    ]


def _query() -> MSSpectrum:
    return _spectrum(
        "query_caffeine",
        195.0877,
        CAFFEINE_PEAKS,
        smiles="Cn1cnc2c1c(=O)n(C)c(=O)n2C",
        formula="C8H10N4O2",
        inchikey=CAFFEINE_INCHIKEY,
        inchikey14=CAFFEINE_INCHIKEY14,
    )


def _strategy(repository: _ReferenceRepository, **kwargs) -> SpectralMatchingStrategy:
    return SpectralMatchingStrategy(
        reference_repository=repository,
        parquet_path=None,
        **kwargs,
    )


def test_predict_returns_positive_descending_scores() -> None:
    strategy = _strategy(_ReferenceRepository(_references()))
    candidates = strategy.predict(_query(), top_k=25)
    assert candidates, "At least one matched reference expected."
    scores = [candidate.score for candidate in candidates]
    assert all(score > 0.0 for score in scores)
    assert scores == sorted(scores, reverse=True)


def test_predict_ranks_identical_structure_first_and_dedupes() -> None:
    strategy = _strategy(_ReferenceRepository(_references()))
    candidates = strategy.predict(_query(), top_k=25)
    assert candidates[0].inchikey == CAFFEINE_INCHIKEY
    assert candidates[0].score > 0.99
    inchikeys = [candidate.inchikey for candidate in candidates]
    assert inchikeys.count(CAFFEINE_INCHIKEY) == 1
    assert all(candidate.score > 0.0 for candidate in candidates)


def test_predict_respects_top_k() -> None:
    strategy = _strategy(_ReferenceRepository(_references()), max_reference_rows=100)
    candidates = strategy.predict(_query(), top_k=1)
    assert len(candidates) == 1
    assert candidates[0].inchikey == CAFFEINE_INCHIKEY


def test_predict_with_modified_cosine_metric() -> None:
    strategy = _strategy(
        _ReferenceRepository(_references()),
        similarity_metric="cosine",
    )
    candidates = strategy.predict(_query(), top_k=25)
    assert candidates
    scores = [candidate.score for candidate in candidates]
    assert all(score > 0.0 for score in scores)
    assert scores == sorted(scores, reverse=True)


def test_predict_skips_missing_parquet_without_raising() -> None:
    strategy = SpectralMatchingStrategy(
        reference_repository=_ReferenceRepository(_references()),
        parquet_path=None,
    )
    candidates = strategy.predict(_query(), top_k=25)
    assert candidates


def test_predict_returns_empty_for_excluded_precursor_window() -> None:
    strategy = _strategy(
        _ReferenceRepository(_references()),
        precursor_tolerance_ppm=0.001,
        match_tolerance_ppm=10.0,
    )
    query = _spectrum(
        "query_unknown",
        300.0000,
        [(100.0, 500.0), (250.0, 999.0)],
        smiles="",
        formula="",
        inchikey="",
        inchikey14="",
    )
    candidates = strategy.predict(query, top_k=25)
    assert candidates == []

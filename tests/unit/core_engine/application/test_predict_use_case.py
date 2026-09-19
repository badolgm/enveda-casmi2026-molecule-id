from __future__ import annotations

from core_engine.application.ports.model import MolecularModelPort
from core_engine.application.use_cases.predict_molecule import (
    PredictMoleculeRequest,
    PredictMoleculeUseCase,
)
from core_engine.domain.models.adduct import ADDUCT_M_PLUS_H
from core_engine.domain.models.candidate import CandidateMolecule
from core_engine.domain.models.spectrum import MSSpectrum, Peak


class _FakeModel(MolecularModelPort):
    name = "fake-strategy"

    def __init__(self, candidates: list[CandidateMolecule]) -> None:
        self._candidates = candidates

    def predict(self, spectrum: MSSpectrum, top_k: int) -> list[CandidateMolecule]:
        return self._candidates[:top_k]


class _FakeSpectra:
    def __init__(self) -> None:
        self._spectrum = MSSpectrum(
            spectrum_id="s1",
            precursor_mz=303.05,
            peaks=(Peak(mz=153.0, intensity=10.0), Peak(mz=303.05, intensity=99.0)),
            adduct=ADDUCT_M_PLUS_H,
        )

    def get_by_id(self, spectrum_id: str) -> MSSpectrum:
        if spectrum_id != "s1":
            raise KeyError(spectrum_id)
        return self._spectrum

    def list_all(self) -> list[MSSpectrum]:
        return [self._spectrum]


def _candidate(score: float) -> CandidateMolecule:
    return CandidateMolecule(
        canonical_smiles="c1ccccc1",
        formula="C6H6",
        exact_mass=78.046950,
        name="Benzene",
        source="test",
        score=score,
    )


def test_execute_returns_ranked_candidates_and_latency() -> None:
    model = _FakeModel([_candidate(0.5), _candidate(0.9)])
    use_case = PredictMoleculeUseCase(
        spectrum_repository=_FakeSpectra(),
        model_ports={"fake-strategy": model},
        default_strategy="fake-strategy",
    )
    result = use_case.execute(PredictMoleculeRequest(spectrum_id="s1", top_k=10))
    assert result.strategy == "fake-strategy"
    assert result.latency_ms >= 0.0
    assert result.spectrum.spectrum_id == "s1"
    assert len(result.candidates) == 2


def test_unknown_strategy_raises() -> None:
    model = _FakeModel([_candidate(0.5)])
    use_case = PredictMoleculeUseCase(
        spectrum_repository=_FakeSpectra(),
        model_ports={"fake-strategy": model},
        default_strategy="fake-strategy",
    )
    try:
        use_case.execute(PredictMoleculeRequest(spectrum_id="s1", strategy="nope"))
    except ValueError as error:
        assert "fake-strategy" in str(error)
    else:
        raise AssertionError("Expected ValueError for unknown strategy")


def test_top_k_is_respected() -> None:
    model = _FakeModel([_candidate(0.5), _candidate(0.9)])
    use_case = PredictMoleculeUseCase(
        spectrum_repository=_FakeSpectra(),
        model_ports={"fake-strategy": model},
        default_strategy="fake-strategy",
    )
    result = use_case.execute(PredictMoleculeRequest(spectrum_id="s1", top_k=1))
    assert len(result.candidates) == 1

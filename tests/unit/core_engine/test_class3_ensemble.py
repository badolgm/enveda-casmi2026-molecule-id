"""Unit tests for the Class 3 generative engine and the ensemble ranker."""

from __future__ import annotations

import pytest

from core_engine.domain.models.candidate import CandidateMolecule
from core_engine.domain.models.spectrum import MSSpectrum, Peak
from core_engine.infrastructure.chemoinformatics.rdkit_adapter import (
    RDKitAdapter,
)
from core_engine.infrastructure.data_sources.in_memory_repositories import (
    InMemoryCandidateRepository,
    InMemorySpectrumRepository,
    MOCK_CANDIDATES,
)
from core_engine.infrastructure.ml_models.class3_generative import (
    NEUTRAL_LOSS_FORMULAS,
    Class3GenerativeStrategy,
)
from core_engine.infrastructure.ml_models.registry import build_strategy_registry
from core_engine.services.ensemble_ranker import (
    DEFAULT_STRATEGY_WEIGHTS,
    EnsembleRanker,
)

pytest.importorskip("rdkit")


@pytest.fixture
def adapter() -> RDKitAdapter:
    return RDKitAdapter(mol_dir=None)


@pytest.fixture
def library() -> InMemoryCandidateRepository:
    return InMemoryCandidateRepository()


@pytest.fixture
def spectra() -> InMemorySpectrumRepository:
    return InMemorySpectrumRepository()


QUERCETIN = MOCK_CANDIDATES[11]  # O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12


def _make_class3(adapter: RDKitAdapter, **kwargs) -> Class3GenerativeStrategy:
    return Class3GenerativeStrategy(chemoinformatics=adapter, **kwargs)


def _candidate(smiles: str, score: float, formula: str = "CO") -> CandidateMolecule:
    return CandidateMolecule(
        canonical_smiles=smiles, formula=formula, exact_mass=100.0, score=score
    )


# --------------------------------------------------------------------------- #
# Class 3: neutral-loss annotation and formula enumeration
# --------------------------------------------------------------------------- #
def test_class3_strategy_name() -> None:
    assert Class3GenerativeStrategy().name == "class3-generative"


def test_class3_annotate_neutral_losses(adapter: RDKitAdapter) -> None:
    strategy = _make_class3(adapter)
    spectrum = MSSpectrum(
        spectrum_id="neutral-loss-test",
        precursor_mz=100.0,
        peaks=(
            Peak(72.0051, 1.0),  # 100 - 72.0051 = 27.9949 ~ CO
            Peak(81.9894, 0.8),  # 100 - 81.9894 = 18.0106 ~ H2O
            Peak(50.0, 0.1),  # 50 Da: no close vocabulary loss
        ),
    )
    annotated = strategy.annotate_neutral_losses(spectrum)
    losses = {note["loss"] for note in annotated}
    assert {"CO", "H2O"} <= losses
    co = next(note for note in annotated if note["loss"] == "CO")
    assert co["ppm"] < strategy._loss_tolerance_ppm


def test_class3_loss_vocabulary_masses_are_exact() -> None:
    assert NEUTRAL_LOSS_FORMULAS["CO"] == pytest.approx(27.994915, abs=1e-4)
    assert NEUTRAL_LOSS_FORMULAS["CO2"] == pytest.approx(43.989830, abs=1e-4)


def test_class3_enumerate_formulas_finds_quercetin(adapter: RDKitAdapter) -> None:
    strategy = _make_class3(adapter)
    formulas = strategy.enumerate_formulas(302.042653, tolerance_ppm=25.0)
    assert formulas, "expected at least one CHNOPS formula for quercetin"
    assert {"C15H10O7"} <= {formula for formula, _mass, _ppm in formulas}
    best_formula, best_mass, best_ppm = formulas[0]
    assert abs(best_ppm) < 25.0
    assert best_formula == "C15H10O7"
    assert best_mass > 0.0


def test_class3_enumerate_formulas_memoized_and_deterministic(adapter: RDKitAdapter) -> None:
    strategy = _make_class3(adapter)
    first = strategy.enumerate_formulas(342.116212)
    second = strategy.enumerate_formulas(342.116212)
    assert first == second
    assert len(strategy._formula_cache) == 1


# --------------------------------------------------------------------------- #
# Class 3: generation pipeline
# --------------------------------------------------------------------------- #
def test_class3_predict_returns_ranked_deduped_valid_candidates(
    adapter: RDKitAdapter, library: InMemoryCandidateRepository
) -> None:
    strategy = _make_class3(adapter, candidate_repository=library)
    spectrum = MSSpectrum(
        spectrum_id="quercetin-303",
        precursor_mz=303.0499,
        peaks=(Peak(257.0450, 1.0), Peak(303.0499, 0.4), Peak(28.5, 0.2), Peak(60.1, 0.15)),
    )
    hits = strategy.predict(spectrum, top_k=10)
    assert 0 < len(hits) <= 10
    smiles = [hit.canonical_smiles for hit in hits]
    assert len(smiles) == len(set(smiles)), "candidates must be unique by SMILES"
    scores = [hit.score for hit in hits]
    assert scores == sorted(scores, reverse=True)
    assert all(0.0 <= score <= 1.0 for score in scores)
    assert all(hit.source == "class3-generative" for hit in hits)
    for hit in hits:
        assert adapter.canonicalize(hit.canonical_smiles) == hit.canonical_smiles
        assert hit.formula
        assert hit.exact_mass > 0.0


def test_class3_predict_is_deterministic(adapter: RDKitAdapter) -> None:
    strategy = _make_class3(adapter, candidate_repository=None, spectral_model=None)
    spectrum = MSSpectrum(
        spectrum_id="determinism-303",
        precursor_mz=303.0499,
        peaks=(Peak(257.0450, 1.0), Peak(60.1, 0.5)),
    )
    first = strategy.predict(spectrum, top_k=8)
    second = strategy.predict(spectrum, top_k=8)
    assert [hit.canonical_smiles for hit in first] == [hit.canonical_smiles for hit in second]
    assert [hit.score for hit in first] == pytest.approx([hit.score for hit in second])


class _LowScoreModel:
    """Spectral model whose retrieval confidence falls below the mutation gate."""

    def __init__(self, candidate: CandidateMolecule, score: float = 0.1) -> None:
        self._candidate = candidate
        self._score = score

    def predict(self, spectrum, top_k: int) -> list[CandidateMolecule]:
        base = self._candidate
        return [
            CandidateMolecule(
                canonical_smiles=base.canonical_smiles,
                formula=base.formula,
                exact_mass=base.exact_mass,
                name=base.name,
                source="low-score-library",
                score=self._score,
            )
        ]


def test_class3_mutates_seeds_when_library_confidence_is_low(
    adapter: RDKitAdapter, spectra: InMemorySpectrumRepository
) -> None:
    seed = MOCK_CANDIDATES[0]
    spectral = _LowScoreModel(
        CandidateMolecule(
            canonical_smiles=seed["smiles"],
            formula=seed["formula"],
            exact_mass=seed["exact_mass"],
        )
    )
    strategy = _make_class3(
        adapter,
        candidate_repository=InMemoryCandidateRepository(),
        spectral_model=spectral,
        mutation_threshold=0.4,
        mutations_per_seed=1,
    )
    spectrum = spectra.get_by_id("casmi2026_mock_001")
    formulas = strategy.enumerate_formulas(spectrum.precursor_neutral_mass)
    mutated = strategy._mutation_candidates(spectrum, formulas, set())
    assert mutated, "expected at least one mutated analogue"
    for smiles, score in mutated:
        assert smiles != seed["smiles"]
        assert adapter.canonicalize(smiles) == smiles
        assert score == pytest.approx(0.55)


def test_class3_no_library_still_generates_scaffold_candidates(
    adapter: RDKitAdapter, spectra: InMemorySpectrumRepository
) -> None:
    strategy = _make_class3(adapter, candidate_repository=None, spectral_model=None)
    hits = strategy.predict(spectra.get_by_id("casmi2026_mock_001"), top_k=5)
    assert len(hits) >= 1
    assert hits[0].score > 0.0


def test_class3_degrades_to_empty_without_rdkit(
    adapter: RDKitAdapter, spectra: InMemorySpectrumRepository, monkeypatch
) -> None:
    monkeypatch.setattr(adapter, "_import_rdkit", lambda: None)
    strategy = _make_class3(adapter)
    assert strategy.predict(spectra.get_by_id("casmi2026_mock_001"), top_k=5) == []


def test_class3_is_wired_in_registry(
    adapter: RDKitAdapter, library: InMemoryCandidateRepository, spectra
) -> None:
    strategies = build_strategy_registry(
        library,
        chemoinformatics=adapter,
        spectral_reference_repository=spectra,
    )
    strategy = strategies["class3-generative"]
    assert isinstance(strategy, Class3GenerativeStrategy)
    hits = strategy.predict(spectra.get_by_id("casmi2026_mock_001"), top_k=5)
    assert 0 < len(hits) <= 5
    assert hits[0].source == "class3-generative"


# --------------------------------------------------------------------------- #
# Ensemble ranker
# --------------------------------------------------------------------------- #
def test_ensemble_weights_defaults() -> None:
    assert DEFAULT_STRATEGY_WEIGHTS["spectral-matching"] == pytest.approx(0.15)
    assert DEFAULT_STRATEGY_WEIGHTS["class2-library"] == pytest.approx(0.55)
    assert DEFAULT_STRATEGY_WEIGHTS["class3-generative"] == pytest.approx(0.30)


def test_ensemble_invalid_mode_and_top_k_raise() -> None:
    with pytest.raises(ValueError):
        EnsembleRanker(mode="median")
    with pytest.raises(ValueError):
        EnsembleRanker(top_k=0)


def test_ensemble_normalization_min_max() -> None:
    ranker = EnsembleRanker()
    assert ranker._normalize_scores([0.5, 0.0]) == pytest.approx([1.0, 0.0])
    assert ranker._normalize_scores([0.7]) == pytest.approx([1.0])
    assert ranker._normalize_scores([0.5, 0.5]) == pytest.approx([1.0, 1.0])


def test_ensemble_weight_dominance_orders_blend() -> None:
    ranker = EnsembleRanker(weights={"spectral-matching": 1.0, "class2-library": 10.0})
    predictions = {
        "spectral-matching": [_candidate("C", 0.9)],
        "class2-library": [_candidate("c1ccccc1", 0.9, formula="C6H6")],
    }
    blended = ranker.blend(predictions)
    assert len(blended) == 2
    assert blended[0].canonical_smiles == "c1ccccc1"
    assert blended[0].score > blended[1].score


def test_ensemble_dedup_by_canonical_smiles() -> None:
    ranker = EnsembleRanker(weights={"spectral-matching": 0.5, "class2-library": 0.5})
    predictions = {
        "spectral-matching": [_candidate("CCO", 1.0, formula="C2H6O")],
        "class2-library": [_candidate("CCO", 0.5, formula="C2H6O")],
    }
    blended = ranker.blend(predictions)
    assert len(blended) == 1
    assert blended[0].canonical_smiles == "CCO"
    assert blended[0].score == pytest.approx(1.0)
    assert blended[0].source == "class2-library+spectral-matching"


def test_ensemble_top_k_caps_output() -> None:
    ranker = EnsembleRanker(top_k=3)
    predictions = {"spectral-matching": [_candidate(f"C{i}", 0.5) for i in range(10)]}
    assert len(ranker.blend(predictions)) == 3


def test_ensemble_ignores_unknown_and_weightless_sources() -> None:
    ranker = EnsembleRanker(weights={"spectral-matching": 1.0})
    predictions = {
        "spectral-matching": [_candidate("CCO", 1.0)],
        "class3-generative": [_candidate("c1ccccc1", 1.0, formula="C6H6")],
        "not-a-strategy": [_candidate("N", 1.0)],
    }
    blended = ranker.blend(predictions)
    assert len(blended) == 1
    assert blended[0].canonical_smiles == "CCO"


def test_ensemble_empty_predictions_returns_empty() -> None:
    ranker = EnsembleRanker()
    assert ranker.blend({}) == []
    assert ranker.blend({"spectral-matching": [], "class2-library": []}) == []
    assert ranker.blend({"unknown-key": [_candidate("C", 1.0)]}) == []


def test_ensemble_spectrum_tie_break_orders_by_ppm() -> None:
    ranker = EnsembleRanker(weights={"spectral-matching": 1.0})
    precursor = 201.007276466621  # neutral 200.0 + proton
    near = CandidateMolecule(canonical_smiles="CC", formula="C2H6", exact_mass=200.0, score=0.9)
    far = CandidateMolecule(canonical_smiles="CN", formula="CHN", exact_mass=200.05, score=0.9)
    spectrum = MSSpectrum(spectrum_id="tie-break", precursor_mz=precursor, peaks=(Peak(51.0, 1.0),))
    blended = ranker.blend({"spectral-matching": [far, near]}, spectrum=spectrum)
    assert blended[0].canonical_smiles == "CC"
    assert blended[0].score == pytest.approx(1.0)


def test_ensemble_rank_mode_prefers_powerful_presence() -> None:
    ranker = EnsembleRanker(mode="rank")
    shared = _candidate("CCO", 0.8, formula="C2H6O")
    other = _candidate("CCN", 0.6)
    predictions = {
        "spectral-matching": [shared, other],
        "class2-library": [shared, other],
    }
    blended = ranker.blend(predictions)
    assert blended[0].canonical_smiles == "CCO"


def test_ensemble_merges_strategies_from_registry(
    adapter: RDKitAdapter, library: InMemoryCandidateRepository, spectra
) -> None:
    strategies = build_strategy_registry(
        library,
        chemoinformatics=adapter,
        spectral_reference_repository=spectra,
    )
    spectrum = spectra.get_by_id("casmi2026_mock_001")
    predictions = {
        name: strategy.predict(spectrum, top_k=10) for name, strategy in strategies.items()
    }
    blended = EnsembleRanker().blend(predictions)
    assert 0 < len(blended) <= 25
    keys = [hit.canonical_smiles for hit in blended]
    assert len(keys) == len(set(keys))
    assert any("spectral-matching" in hit.source for hit in blended)

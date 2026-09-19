from __future__ import annotations

import pytest

from core_engine.infrastructure.data_sources.in_memory_repositories import (
    MOCK_CANDIDATES,
    InMemoryCandidateRepository,
    InMemorySpectrumRepository,
)
from core_engine.infrastructure.ml_models.class1_retrieval import Class1RetrievalStrategy


@pytest.fixture()
def pipeline() -> tuple[InMemorySpectrumRepository, Class1RetrievalStrategy]:
    spectra = InMemorySpectrumRepository()
    candidates = InMemoryCandidateRepository()
    strategy = Class1RetrievalStrategy(candidates, tolerance_ppm=10.0)
    return spectra, strategy


def test_mock_library_is_curated() -> None:
    assert len(MOCK_CANDIDATES) == 25


def test_full_predict_flow_ranks_quercetin_first(pipeline) -> None:
    spectra, strategy = pipeline
    spectrum = spectra.get_by_id("casmi2026_mock_001")
    candidates = strategy.predict(spectrum, top_k=25)
    assert len(candidates) == 25
    assert candidates[0].name == "Quercetin"
    assert candidates[0].score > 0.99


def test_scores_are_sorted_descending(pipeline) -> None:
    spectra, strategy = pipeline
    spectrum = spectra.get_by_id("casmi2026_mock_004")
    candidates = strategy.predict(spectrum, top_k=25)
    scores = [candidate.score for candidate in candidates]
    assert scores == sorted(scores, reverse=True)
    assert candidates[0].name == "Lidocaine"

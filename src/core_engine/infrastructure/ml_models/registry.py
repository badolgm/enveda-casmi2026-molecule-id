from __future__ import annotations

from core_engine.application.ports.model import MolecularModelPort
from core_engine.application.ports.repository import CandidateRepositoryPort
from core_engine.infrastructure.ml_models.class1_retrieval import Class1RetrievalStrategy
from core_engine.infrastructure.ml_models.class2_library import Class2LibraryStrategy
from core_engine.infrastructure.ml_models.class3_generative import Class3GenerativeStrategy


def build_strategy_registry(
    candidate_repository: CandidateRepositoryPort,
    *,
    tolerance_ppm: float = 10.0,
    score_decay: float = 1.0,
) -> dict[str, MolecularModelPort]:
    """Assemble the wireable prediction strategies keyed by stable name."""
    return {
        Class1RetrievalStrategy.name: Class1RetrievalStrategy(
            candidate_repository,
            tolerance_ppm=tolerance_ppm,
            score_decay=score_decay,
        ),
        Class2LibraryStrategy.name: Class2LibraryStrategy(),
        Class3GenerativeStrategy.name: Class3GenerativeStrategy(),
    }

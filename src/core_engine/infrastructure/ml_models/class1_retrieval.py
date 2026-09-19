from __future__ import annotations

import math

from core_engine.application.ports.model import MolecularModelPort
from core_engine.application.ports.repository import CandidateRepositoryPort
from core_engine.domain.models.candidate import CandidateMolecule
from core_engine.domain.models.spectrum import MSSpectrum


class Class1RetrievalStrategy(MolecularModelPort):
    """CASMI Class 1 retrieval: candidate-library screening + precursor m/z score.

    Candidates are screened by precursor mass error, scored with a Gaussian
    decay of the ppm deviation, and returned best-first.
    """

    name = "class1-retrieval"

    def __init__(
        self,
        candidate_repository: CandidateRepositoryPort,
        tolerance_ppm: float = 10.0,
        score_decay: float = 1.0,
    ) -> None:
        self._candidate_repository = candidate_repository
        self._tolerance_ppm = tolerance_ppm
        self._score_decay = score_decay

    def predict(self, spectrum: MSSpectrum, top_k: int) -> list[CandidateMolecule]:
        candidates = self._candidate_repository.list_all()
        scored: list[tuple[float, CandidateMolecule]] = []
        for candidate in candidates:
            error_ppm = candidate.mass_error_ppm(spectrum.precursor_mz, spectrum.adduct)
            normalized = error_ppm / self._tolerance_ppm
            score = math.exp(-self._score_decay * normalized * normalized)
            scored.append((score, candidate))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            CandidateMolecule(
                canonical_smiles=candidate.canonical_smiles,
                formula=candidate.formula,
                exact_mass=candidate.exact_mass,
                name=candidate.name,
                inchikey=candidate.inchikey,
                source=candidate.source,
                score=round(score, 6),
            )
            for score, candidate in scored[:top_k]
        ]

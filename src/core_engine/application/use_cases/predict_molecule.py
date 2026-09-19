from __future__ import annotations

import time
from dataclasses import dataclass

from core_engine.application.ports.model import MolecularModelPort
from core_engine.application.ports.repository import (
    SpectrumRepositoryPort,
    SpectrumNotFoundError,
)
from core_engine.domain.models.candidate import CandidateMolecule
from core_engine.domain.models.spectrum import MSSpectrum


@dataclass(frozen=True)
class PredictMoleculeRequest:
    spectrum_id: str
    strategy: str | None = None
    top_k: int = 25
    inline_spectrum: MSSpectrum | None = None


@dataclass
class PredictMoleculeResult:
    spectrum: MSSpectrum
    candidates: list[CandidateMolecule]
    strategy: str
    latency_ms: float


class PredictMoleculeUseCase:
    """Orchestrates spectrum retrieval + model prediction + candidate ranking.

    Dependencies are injected as ports, keeping this use case free of any
    infrastructure or framework knowledge.
    """

    def __init__(
        self,
        spectrum_repository: SpectrumRepositoryPort,
        model_ports: dict[str, MolecularModelPort],
        default_strategy: str,
    ) -> None:
        self._spectrum_repository = spectrum_repository
        self._model_ports = model_ports
        self._default_strategy = default_strategy

    def supported_strategies(self) -> list[str]:
        """Stable names of all wireable prediction strategies."""
        return sorted(self._model_ports.keys())

    @staticmethod
    def build_request(
        spectrum_id: str,
        *,
        strategy: str | None = None,
        top_k: int = 25,
    ) -> PredictMoleculeRequest:
        """Construct a validated predict request for a known spectrum id."""
        return PredictMoleculeRequest(spectrum_id=spectrum_id, strategy=strategy, top_k=top_k)

    def execute(self, request: PredictMoleculeRequest) -> PredictMoleculeResult:
        spectrum = self._resolve_spectrum(request)
        strategy_name = request.strategy or self._default_strategy
        if strategy_name not in self._model_ports:
            raise ValueError(
                f"Unknown strategy '{strategy_name}'. Available: {self.supported_strategies()}"
            )
        started = time.perf_counter()
        candidates = self._model_ports[strategy_name].predict(spectrum, top_k=request.top_k)
        latency_ms = (time.perf_counter() - started) * 1000.0
        return PredictMoleculeResult(
            spectrum=spectrum,
            candidates=candidates,
            strategy=strategy_name,
            latency_ms=round(latency_ms, 3),
        )

    def _resolve_spectrum(self, request: PredictMoleculeRequest) -> MSSpectrum:
        if request.inline_spectrum is not None:
            return request.inline_spectrum
        try:
            return self._spectrum_repository.get_by_id(request.spectrum_id)
        except SpectrumNotFoundError as error:
            raise SpectrumNotFoundError(
                f"Spectrum '{request.spectrum_id}' is not available."
            ) from error

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from core_engine.application.ports.repository import SpectrumNotFoundError
from core_engine.application.use_cases.predict_molecule import PredictMoleculeRequest
from core_engine.domain.models.adduct import ADDUCTS
from core_engine.domain.models.spectrum import MSSpectrum, Peak
from platform_app.api.service_container import get_container

router = APIRouter(prefix="/predict", tags=["predict"])


class PeakPayload(BaseModel):
    mz: float = Field(gt=0)
    intensity: float = Field(ge=0)


class PredictRequest(BaseModel):
    spectrum_id: str | None = None
    peaks: list[PeakPayload] | None = None
    precursor_mz: float = Field(gt=0)
    adduct: str = "[M+H]+"
    strategy: str | None = None
    top_k: int = Field(default=25, ge=1, le=100)


class CandidatePayload(BaseModel):
    rank: int
    smiles: str
    formula: str
    exact_mass: float
    name: str | None
    inchikey: str | None
    source: str
    score: float


class PredictResponse(BaseModel):
    spectrum_id: str
    strategy: str
    latency_ms: float
    candidates: list[CandidatePayload]


@router.post("", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    container = get_container()
    use_case = container.predict_use_case
    try:
        result = use_case.execute(
            PredictMoleculeRequest(
                spectrum_id=payload.spectrum_id or "inline-spectrum",
                strategy=payload.strategy,
                top_k=payload.top_k,
                inline_spectrum=_build_spectrum(payload),
            )
        )
    except SpectrumNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return PredictResponse(
        spectrum_id=result.spectrum.spectrum_id,
        strategy=result.strategy,
        latency_ms=result.latency_ms,
        candidates=[
            CandidatePayload(
                rank=rank,
                smiles=candidate.canonical_smiles,
                formula=candidate.formula,
                exact_mass=candidate.exact_mass,
                name=candidate.name,
                inchikey=candidate.inchikey,
                source=candidate.source,
                score=candidate.score,
            )
            for rank, candidate in enumerate(result.candidates, start=1)
        ],
    )


def _build_spectrum(payload: PredictRequest) -> MSSpectrum:
    if payload.spectrum_id:
        return get_container().spectrum_repository.get_by_id(payload.spectrum_id)
    if not payload.peaks:
        raise ValueError("Provide either spectrum_id or an inline peaks list.")
    adduct = ADDUCTS.get(payload.adduct)
    if adduct is None:
        raise ValueError(f"Unknown adduct '{payload.adduct}'.")
    return MSSpectrum(
        spectrum_id="inline-spectrum",
        precursor_mz=payload.precursor_mz,
        peaks=tuple(Peak(mz=peak.mz, intensity=peak.intensity) for peak in payload.peaks),
        adduct=adduct,
        metadata={"mode": "inline"},
    )

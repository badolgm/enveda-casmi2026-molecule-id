from __future__ import annotations

from fastapi import APIRouter, HTTPException

from core_engine.application.ports.repository import SpectrumNotFoundError
from platform_app.api.service_container import get_container

router = APIRouter(prefix="/spectra", tags=["spectra"])


@router.get("/{spectrum_id}")
def get_spectrum(spectrum_id: str) -> dict:
    container = get_container()
    try:
        spectrum = container.spectrum_repository.get_by_id(spectrum_id)
    except SpectrumNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    return {
        "spectrum_id": spectrum.spectrum_id,
        "precursor_mz": spectrum.precursor_mz,
        "adduct": spectrum.adduct.name,
        "neutral_mass": spectrum.precursor_neutral_mass,
        "peaks": [{"mz": peak.mz, "intensity": peak.intensity} for peak in spectrum.peaks],
        "metadata": spectrum.metadata,
    }


@router.get("")
def list_spectra() -> list[str]:
    return [spectrum.spectrum_id for spectrum in get_container().spectrum_repository.list_all()]

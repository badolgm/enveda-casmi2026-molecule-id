from __future__ import annotations

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response

from core_engine.infrastructure.chemoinformatics.rdkit_adapter import RdkitUnavailableError
from platform_app.api.service_container import get_container

router = APIRouter(prefix="/structures", tags=["structures"])


@router.get("/{smiles}/image")
def structure_image(smiles: str) -> Response:
    container = get_container()
    try:
        png = container.rdkit.draw_png(smiles)
    except (RdkitUnavailableError, ValueError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    return Response(content=png, media_type="image/png")

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from config.logging import configure_logging, get_logger
from config.settings import Settings, settings
from platform_app.api.v1.endpoints import health, predict, spectra, structures

logger = get_logger(__name__)


def create_app(app_settings: Settings | None = None) -> FastAPI:
    app_settings = app_settings or settings
    configure_logging(level=app_settings.log_level.upper())

    app = FastAPI(
        title=app_settings.app_name,
        version=app_settings.app_version,
        description="Rest API for the Enveda CASMI 2026 molecule identification engine.",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=app_settings.api.allowed_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(health.router)
    app.include_router(spectra.router, prefix="/api/v1")
    app.include_router(predict.router, prefix="/api/v1")
    app.include_router(structures.router, prefix="/api/v1")

    logger.info("Application initialized", extra={"version": app_settings.app_version})
    return app


app = create_app()

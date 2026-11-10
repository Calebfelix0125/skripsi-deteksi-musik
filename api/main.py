"""Modular monolith + FastAPI (bukan microservices — lihat audit §35)."""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI

from api import config
from api.db.pool import close_pool, init_pool
from api.routes.analyze import router as analyze_router
from api.routes.auth import router as auth_router
from api.routes.history import router as history_router
from api.services.analyze import init_predictor


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Keduanya FAIL LOUD di startup, bukan di request pertama. Server yang
    # menyala tapi tidak bisa menyambung database atau memuat model adalah
    # kegagalan yang menyamar jadi keberhasilan.
    init_pool()
    config.AUDIO_STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    init_predictor(config.XGB_ARTIFACT, config.RESNET_ARTIFACT, config.DEVICE)
    yield
    close_pool()


app = FastAPI(title="AIGM Detection API", version="1.0.0", lifespan=lifespan)
app.include_router(auth_router)
app.include_router(analyze_router)
app.include_router(history_router)


@app.get("/healthz")
def healthz():
    from api.services.analyze import _PREDICTOR

    return {
        "status": "ok" if _PREDICTOR is not None else "artifact_not_loaded",
        "models_loaded": _PREDICTOR.model_names if _PREDICTOR else [],
    }

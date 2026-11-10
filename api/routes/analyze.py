from __future__ import annotations

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from api.deps import CurrentUser
from api.schemas.analyze import AnalyzeResponse
from api.schemas.auth import UserOut
from api.security.upload import UploadError
from api.services.analyze import analyze_upload, get_predictor

router = APIRouter(prefix="/api/v1", tags=["analyze"])


@router.post("/analyze", response_model=AnalyzeResponse)
async def analyze(file: UploadFile = File(...),
                  model: str | None = Form(default=None),
                  user: UserOut = CurrentUser):
    """Butuh autentikasi: hasilnya disimpan atas nama user yang sedang masuk.

    `model` (field form, opsional): "xgboost" atau "resnet18". Kosong = semua
    model yang dimuat dijalankan."""
    try:
        return analyze_upload(file.file, file.filename or "upload", user.id,
                              model or None)
    except UploadError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@router.get("/models")
async def models():
    p = get_predictor()
    return {"versions": p.versions,
            "models_loaded": p.model_names,
            # akurasi data uji per lagu, dari metrics.json artifact (bisa null)
            "accuracy": p.accuracies,
            "preprocess": p.pcfg.model_dump(mode="json"),
            "aggregation": {k: v.model_dump(mode="json") for k, v in p.aggs.items()}}

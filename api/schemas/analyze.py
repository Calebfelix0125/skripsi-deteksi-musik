"""Kontrak request/response API."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ModelResult(BaseModel):
    name: str
    version: str
    label: Literal["ai", "real"]
    probability_ai: float
    # Ambang ada DI SINI, bukan di AnalyzeMeta: setiap model memilih ambangnya
    # sendiri di validasinya sendiri, dan nilainya berbeda jauh antar model.
    # Satu nilai di level meta akan salah untuk salah satu model.
    threshold_used: float
    segment_probabilities: list[float]
    dispersion: float
    confidence_band: Literal["low", "medium", "high"]
    inference_time_ms: float


class AnalyzeInput(BaseModel):
    filename_original: str
    duration_sec: float
    detected_format: str
    n_segments_analyzed: int


class AnalyzeMeta(BaseModel):
    preprocess_config_hash: str
    aggregation_method: str
    total_time_ms: float
    api_version: str = "v1"


class AnalyzeResponse(BaseModel):
    request_id: str
    status: Literal["ok"] = "ok"
    input: AnalyzeInput
    models: dict[str, ModelResult]
    meta: AnalyzeMeta
    disclaimer: str = Field(
        default=(
            "Detektor musik AI tidak reliabel di luar domain pelatihannya. "
            "Hasil ini tidak boleh dipakai sebagai bukti tunggal bahwa sebuah "
            "karya dibuat oleh AI."
        )
    )


class ErrorResponse(BaseModel):
    status: Literal["error"] = "error"
    detail: str

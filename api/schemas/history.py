"""Kontrak response riwayat analisis."""
from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict


class ResultOut(BaseModel):
    # Pydantic v2 memproteksi awalan `model_` dan akan memperingatkan soal
    # bentrok namespace. Kolomnya memang bernama model_name/model_version di
    # database, jadi proteksinya dimatikan alih-alih nama kolom diubah.
    model_config = ConfigDict(protected_namespaces=())

    model_name: str
    model_version: str
    threshold_used: float
    label: Literal["ai", "real"]
    probability_ai: float
    dispersion: float
    confidence_band: Literal["low", "medium", "high"]


class HistoryItem(BaseModel):
    id: str
    filename_original: str
    duration_sec: float
    detected_format: str
    file_size_bytes: int
    created_at: datetime
    results: list[ResultOut]


class HistoryPage(BaseModel):
    total: int
    items: list[HistoryItem]

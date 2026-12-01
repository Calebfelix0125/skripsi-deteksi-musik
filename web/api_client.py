"""Pembungkus HTTP ke FastAPI. Satu-satunya tempat Streamlit tahu soal jaringan.

Streamlit TIDAK menyentuh database dan TIDAK meng-import ml/. Seluruh logika
tetap di FastAPI; berkas ini hanya menerjemahkan panggilan jadi HTTP.
"""
from __future__ import annotations

import os

import requests

BASE_URL = os.environ.get("API_BASE_URL", "http://localhost:8000")
TIMEOUT = 30


class ApiError(Exception):
    """`fields` terisi hanya untuk galat validasi pydantic (422):
    {nama_kolom: pesan}, supaya UI bisa menaruh pesan di bawah kolomnya."""

    def __init__(self, status: int, detail: str, fields: dict[str, str] | None = None):
        super().__init__(detail)
        self.status = status
        self.detail = detail
        self.fields = fields or {}


def _urai_detail(detail) -> tuple[str, dict[str, str]]:
    """Galat validasi pydantic berbentuk list [{loc: [...], msg: ...}]."""
    if isinstance(detail, list):
        fields = {}
        for d in detail:
            loc = d.get("loc") or []
            kolom = str(loc[-1]) if loc else ""
            fields.setdefault(kolom, d.get("msg", str(d)))
        return "; ".join(fields.values()), fields
    return str(detail), {}


def _kirim(metode: str, path: str, *, json=None, token: str | None = None,
           timeout: int = TIMEOUT):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        r = requests.request(metode, f"{BASE_URL}{path}", json=json,
                             headers=headers, timeout=timeout)
    except requests.ConnectionError as exc:
        raise ApiError(0, f"Tidak dapat menghubungi server di {BASE_URL}. "
                          "Pastikan uvicorn sudah jalan.") from exc
    except requests.Timeout as exc:
        raise ApiError(0, "Server tidak merespons dalam waktu yang wajar.") from exc

    if r.status_code >= 400:
        try:
            detail = r.json().get("detail", r.text)
        except ValueError:
            detail = r.text or f"HTTP {r.status_code}"
        detail, fields = _urai_detail(detail)    # galat validasi pydantic
        raise ApiError(r.status_code, detail, fields)

    return None if r.status_code == 204 else r.json()


def register(email: str, password: str, display_name: str | None) -> dict:
    return _kirim("POST", "/api/v1/auth/register",
                  json={"email": email, "password": password,
                        "display_name": display_name or None})


def login(email: str, password: str) -> dict:
    return _kirim("POST", "/api/v1/auth/login",
                  json={"email": email, "password": password})


def me(token: str) -> dict:
    return _kirim("GET", "/api/v1/auth/me", token=token)


def logout(token: str) -> None:
    _kirim("POST", "/api/v1/auth/logout", token=token)


def health() -> dict:
    return _kirim("GET", "/healthz")


def models() -> dict:
    """Model yang sedang dimuat server + konfigurasi preprocessing-nya."""
    return _kirim("GET", "/api/v1/models")


# --- analisis & riwayat ----------------------------------------------------

def analyze(token: str, nama_berkas: str, data: bytes,
            model: str | None = None) -> dict:
    """Unggah audio. Timeout dilonggarkan: inference bisa memakan puluhan detik.

    `model`: "xgboost" / "resnet18". None = server menjalankan semua model."""
    try:
        r = requests.post(f"{BASE_URL}/api/v1/analyze",
                          files={"file": (nama_berkas, data)},
                          data={"model": model} if model else None,
                          headers={"Authorization": f"Bearer {token}"},
                          timeout=300)
    except requests.ConnectionError as exc:
        raise ApiError(0, f"Tidak dapat menghubungi server di {BASE_URL}.") from exc
    except requests.Timeout as exc:
        raise ApiError(0, "Analisis melebihi 5 menit dan dihentikan.") from exc
    if r.status_code >= 400:
        try:
            d = r.json().get("detail", r.text)
        except ValueError:
            d = r.text or f"HTTP {r.status_code}"
        if isinstance(d, list):
            d = "; ".join(x.get("msg", str(x)) for x in d)
        raise ApiError(r.status_code, str(d))
    return r.json()


def history(token: str, limit: int = 20, offset: int = 0) -> dict:
    return _kirim("GET", f"/api/v1/history?limit={limit}&offset={offset}", token=token)


def history_detail(token: str, analysis_id: str) -> dict:
    return _kirim("GET", f"/api/v1/history/{analysis_id}", token=token)


def history_delete(token: str, analysis_id: str) -> None:
    _kirim("DELETE", f"/api/v1/history/{analysis_id}", token=token)


def minta_verifikasi(token: str, analysis_id: str) -> None:
    """Minta server mengirim audio analisis ini ke ahli lewat email.

    Timeout dilonggarkan: server mengunggah lampiran sampai 20 MB ke server
    email sebelum membalas."""
    _kirim("POST", f"/api/v1/history/{analysis_id}/verify", token=token,
           timeout=180)


def history_audio(token: str, analysis_id: str) -> bytes:
    """Mengembalikan byte audio. Kepemilikan dicek di server."""
    r = requests.get(f"{BASE_URL}/api/v1/history/{analysis_id}/audio",
                     headers={"Authorization": f"Bearer {token}"}, timeout=TIMEOUT)
    if r.status_code >= 400:
        raise ApiError(r.status_code, "Audio tidak dapat diambil.")
    return r.content

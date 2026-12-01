from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse

from api.deps import CurrentUser
from api.schemas.auth import UserOut
from api.schemas.history import HistoryItem, HistoryPage
from api.services import history as svc
from api.services import verifikasi

router = APIRouter(prefix="/api/v1/history", tags=["history"])


@router.get("", response_model=HistoryPage)
def daftar(limit: int = Query(20, ge=1, le=100), offset: int = Query(0, ge=0),
           user: UserOut = CurrentUser):
    return svc.daftar(user.id, limit, offset)


@router.get("/{analysis_id}", response_model=HistoryItem)
def detail(analysis_id: str, user: UserOut = CurrentUser):
    try:
        return svc.detail(user.id, analysis_id)
    except svc.HistoryError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc))


@router.get("/{analysis_id}/audio")
def audio(analysis_id: str, user: UserOut = CurrentUser):
    """Kepemilikan dicek di dalam query, bukan sesudahnya."""
    try:
        path, nama, fmt = svc.berkas_audio(user.id, analysis_id)
    except svc.HistoryError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc))
    return FileResponse(path, media_type=f"audio/{fmt}", filename=nama)


@router.post("/{analysis_id}/verify")
def verifikasi_ahli(analysis_id: str, user: UserOut = CurrentUser):
    """Kirim audio analisis ini ke ahli lewat email.

    Berkasnya diambil lewat berkas_audio(), jadi kepemilikan dicek dengan cara
    yang sama seperti endpoint /audio: user tidak bisa mengirim audio milik
    orang lain hanya dengan menebak id."""
    try:
        path, nama, fmt = svc.berkas_audio(user.id, analysis_id)
    except svc.HistoryError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc))
    try:
        verifikasi.kirim_audio(nama_user=user.display_name, email_user=user.email,
                               path=path, nama_berkas=nama, format_audio=fmt)
    except verifikasi.VerifikasiError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc))
    return {"status": "terkirim"}


@router.delete("/{analysis_id}", status_code=204)
def hapus(analysis_id: str, user: UserOut = CurrentUser):
    try:
        svc.hapus(user.id, analysis_id)
    except svc.HistoryError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc))

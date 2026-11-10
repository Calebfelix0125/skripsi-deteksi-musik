"""Riwayat analisis. Setiap query WAJIB menyaring berdasarkan user_id.

Aturan yang tidak boleh dilanggar di berkas ini: `user_id` selalu berasal dari
token, tidak pernah dari parameter request. Mengambilnya dari request adalah
lubang IDOR klasik -- user cukup mengganti angka di URL untuk membaca riwayat
orang lain.
"""
from __future__ import annotations

from psycopg.rows import dict_row

from api.config import AUDIO_STORAGE_DIR
from api.db.pool import db
from api.schemas.history import HistoryItem, HistoryPage
from api.security.upload import hapus_permanen

# Dipakai bersama oleh daftar dan detail supaya bentuk datanya tidak pernah
# berbeda antara dua endpoint.
_PILIH = """
    SELECT a.id, a.filename_original, a.duration_sec, a.detected_format,
           a.file_size_bytes, a.created_at,
           COALESCE(
             json_agg(
               json_build_object(
                 'model_name',      r.model_name,
                 'model_version',   r.model_version,
                 'threshold_used',  r.threshold_used,
                 'label',           r.label,
                 'probability_ai',  r.probability_ai,
                 'dispersion',      r.dispersion,
                 'confidence_band', r.confidence_band
               ) ORDER BY r.model_name
             ) FILTER (WHERE r.id IS NOT NULL),
             '[]'
           ) AS results
    FROM analyses a
    LEFT JOIN analysis_results r ON r.analysis_id = a.id
"""


class HistoryError(ValueError):
    def __init__(self, message: str, status_code: int = 404):
        super().__init__(message)
        self.status_code = status_code


def daftar(user_id: int, limit: int = 20, offset: int = 0) -> HistoryPage:
    with db() as conn, conn.cursor(row_factory=dict_row) as cur:
        cur.execute("SELECT count(*) AS n FROM analyses WHERE user_id = %s", (user_id,))
        total = cur.fetchone()["n"]

        cur.execute(
            _PILIH + """
            WHERE a.user_id = %s
            GROUP BY a.id
            ORDER BY a.created_at DESC
            LIMIT %s OFFSET %s
            """,
            (user_id, limit, offset),
        )
        return HistoryPage(total=total,
                           items=[HistoryItem(**r) for r in cur.fetchall()])


def detail(user_id: int, analysis_id: str) -> HistoryItem:
    with db() as conn, conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            _PILIH + " WHERE a.id = %s AND a.user_id = %s GROUP BY a.id",
            (analysis_id, user_id),
        )
        row = cur.fetchone()
        if row is None:
            # Pesan yang SAMA untuk "tidak ada" dan "milik orang lain".
            # Membedakannya akan membocorkan keberadaan analisis milik user lain.
            raise HistoryError("Analisis tidak ditemukan.", 404)
        return HistoryItem(**row)


def berkas_audio(user_id: int, analysis_id: str) -> tuple[str, str, str]:
    """-> (path_lengkap, nama_untuk_diunduh, format)"""
    with db() as conn, conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            "SELECT storage_key, filename_original, detected_format "
            "FROM analyses WHERE id = %s AND user_id = %s",
            (analysis_id, user_id),
        )
        row = cur.fetchone()
        if row is None:
            raise HistoryError("Analisis tidak ditemukan.", 404)

    from pathlib import Path
    # Path(...).name membuang komponen direktori apa pun -- kalau isi kolom
    # storage_key sampai dirusak menjadi "../../etc/passwd", yang terbaca tetap
    # "passwd" di dalam direktori penyimpanan.
    p = AUDIO_STORAGE_DIR / Path(row["storage_key"]).name
    if not p.exists():
        raise HistoryError("Berkas audionya sudah tidak ada di server.", 410)
    return str(p), row["filename_original"], row["detected_format"]


def hapus(user_id: int, analysis_id: str) -> None:
    """Hapus satu analisis milik user. analysis_results ikut terhapus lewat
    CASCADE; berkas fisiknya TIDAK -- itu harus dilakukan di sini."""
    with db() as conn, conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            "DELETE FROM analyses WHERE id = %s AND user_id = %s "
            "RETURNING storage_key",
            (analysis_id, user_id),
        )
        row = cur.fetchone()
        if row is None:
            raise HistoryError("Analisis tidak ditemukan.", 404)

    # Dilakukan SETELAH commit. Kalau urutannya dibalik dan transaksinya
    # gagal, berkasnya sudah telanjur hilang padahal barisnya masih ada.
    hapus_permanen(row["storage_key"], AUDIO_STORAGE_DIR)

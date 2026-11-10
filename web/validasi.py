"""Validasi kolom form autentikasi di sisi UI.

Aturannya MENYALIN aturan server (api/schemas/auth.py dan
api/security/password.py) supaya user mendapat pesan di bawah kolom yang
salah tanpa menunggu bolak-balik ke server. Server tetap memvalidasi; kalau
ada yang lolos di sini, pesannya dipetakan ke kolom lewat ApiError.fields.
"""
from __future__ import annotations

import re

PASSWORD_MIN = 8        # = PASSWORD_MIN_LEN di api/config.py
PASSWORD_MAKS_BYTE = 72  # = PASSWORD_MAX_BYTES di api/config.py

# Cukup ketat untuk menangkap salah ketik umum; keputusan akhir tetap di
# server (EmailStr), yang pesannya juga dipetakan ke kolom email.
_POLA_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]{2,}$")

#: Terjemahan pesan validasi pydantic (per kolom) ke bahasa Indonesia.
_TERJEMAHAN = {
    "email": "Format email tidak valid.",
    "password": f"Password minimal {PASSWORD_MIN} karakter.",
}


def email(nilai: str) -> str | None:
    nilai = (nilai or "").strip()
    if not nilai:
        return "Email wajib diisi."
    if not _POLA_EMAIL.match(nilai):
        return "Format email tidak valid, contoh: nama@contoh.com."
    return None


def password(nilai: str, *, untuk_daftar: bool) -> str | None:
    if not nilai:
        return "Password wajib diisi."
    if untuk_daftar:
        if len(nilai) < PASSWORD_MIN:
            return f"Password minimal {PASSWORD_MIN} karakter."
        if len(nilai.encode("utf-8")) > PASSWORD_MAKS_BYTE:
            return f"Password terlalu panjang (maksimal {PASSWORD_MAKS_BYTE} byte)."
    return None


def password_ulang(nilai: str, ulang: str) -> str | None:
    if not ulang:
        return "Ulangi password Anda."
    if nilai != ulang:
        return "Kedua password tidak sama."
    return None


def petakan_galat_server(status: int, detail: str, fields: dict[str, str]) -> dict[str, str]:
    """-> {nama_kolom: pesan}. Kolom yang tidak dikenali masuk ke kunci ''
    (ditampilkan di bawah form)."""
    hasil: dict[str, str] = {}
    for kolom, pesan in fields.items():
        hasil[kolom] = _TERJEMAHAN.get(kolom, pesan)
    if hasil:
        return hasil
    if status in (404, 409):                # email tidak terdaftar / sudah ada
        return {"email": detail}
    if status == 401:                       # " password salah."
        return {"password": detail}
    return {"": detail}

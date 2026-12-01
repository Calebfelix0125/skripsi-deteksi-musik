"""Konfigurasi aplikasi web. Dibaca dari environment / berkas .env.

Tidak ada satu pun kredensial yang ditulis di kode. `.env` ada di .gitignore
supaya password database tidak pernah ikut ter-commit.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")


# --- database --------------------------------------------------------------
# Sengaja SEBUAH FUNGSI, bukan konstanta modul. Kalau nilainya diambil saat
# import, seluruh paket api/ jadi tidak dapat di-import tanpa database --
# termasuk oleh unit test yang sama sekali tidak menyentuh database.
def database_url() -> str:
    nilai = os.environ.get("DATABASE_URL")
    if not nilai:
        raise RuntimeError(
            "Environment variable DATABASE_URL belum diisi. Salin .env.example "
            "menjadi .env lalu isi nilainya."
        )
    return nilai

# --- sesi ------------------------------------------------------------------
# 7 hari [ENG]. Cukup lama supaya user tidak login berulang kali, cukup pendek
# supaya cookie yang tercuri tidak berlaku selamanya.
SESSION_TTL_DAYS: int = int(os.environ.get("SESSION_TTL_DAYS", "7"))

# --- artifact model --------------------------------------------------------
XGB_ARTIFACT: str = os.environ.get("XGB_ARTIFACT", "models/xgboost/cw_off")
# Kosong -> aplikasi jalan dengan cabang XGBoost saja.
RESNET_ARTIFACT: str | None = os.environ.get("RESNET_ARTIFACT") or None
DEVICE: str = os.environ.get("DEVICE", "cpu")

# --- penyimpanan audio -----------------------------------------------------
AUDIO_STORAGE_DIR: Path = Path(os.environ.get("AUDIO_STORAGE_DIR", "storage/audio"))

# --- verifikasi ahli (email) -----------------------------------------------
# Kotak surat MILIK APLIKASI yang dipakai mengirim audio ke ahli; lihat
# api/services/verifikasi.py. Untuk Gmail: aktifkan Verifikasi 2 Langkah di
# akun SMTP_USER, buat App Password, lalu isi SMTP_PASSWORD di .env. Selama
# salah satu dari SMTP_USER / SMTP_PASSWORD / EMAIL_AHLI kosong, endpoint
# verifikasi membalas 503 dan bagian lain aplikasi tetap berjalan.
SMTP_HOST: str = os.environ.get("SMTP_HOST", "smtp.gmail.com")
SMTP_PORT: int = int(os.environ.get("SMTP_PORT", "587"))
# "starttls" (port 587), "ssl" (port 465), atau "none" (HANYA ke localhost,
# untuk server SMTP tiruan saat pengujian).
SMTP_KEAMANAN: str = os.environ.get("SMTP_KEAMANAN", "starttls").strip().lower()
SMTP_USER: str | None = os.environ.get("SMTP_USER") or None
SMTP_PASSWORD: str | None = os.environ.get("SMTP_PASSWORD") or None
# Alamat ahli yang menerima permintaan verifikasi.
EMAIL_AHLI: str | None = os.environ.get("EMAIL_AHLI") or None

# --- aturan password -------------------------------------------------------
# bcrypt hanya memakai 72 byte pertama dan MENGABAIKAN sisanya secara diam-diam.
# Batas ini membuatnya ditolak terang-terangan, bukan dipotong tanpa
# sepengetahuan user -- kalau dipotong, "password panjang" jadi ilusi keamanan.
PASSWORD_MIN_LEN = 8
PASSWORD_MAX_BYTES = 72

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

# --- aturan password -------------------------------------------------------
# bcrypt hanya memakai 72 byte pertama dan MENGABAIKAN sisanya secara diam-diam.
# Batas ini membuatnya ditolak terang-terangan, bukan dipotong tanpa
# sepengetahuan user -- kalau dipotong, "password panjang" jadi ilusi keamanan.
PASSWORD_MIN_LEN = 8
PASSWORD_MAX_BYTES = 72

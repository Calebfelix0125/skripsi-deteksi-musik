"""Hash password. bcrypt langsung, tanpa passlib.

passlib 1.7.4 (rilis terakhir 2020) bermasalah dengan bcrypt >= 4 dan
memunculkan peringatan saat membaca versi. Memakai bcrypt langsung
menghilangkan satu lapisan sekaligus satu sumber kerusakan.
"""
from __future__ import annotations

import bcrypt

from api.config import PASSWORD_MAX_BYTES, PASSWORD_MIN_LEN


class PasswordError(ValueError):
    pass


def validate(password: str) -> None:
    if len(password) < PASSWORD_MIN_LEN:
        raise PasswordError(f"Password minimal {PASSWORD_MIN_LEN} karakter.")
    if len(password.encode("utf-8")) > PASSWORD_MAX_BYTES:
        # Ditolak, BUKAN dipotong. bcrypt mengabaikan byte ke-73 dan seterusnya
        # secara diam-diam; kalau dipotong, user mengira passwordnya panjang
        # padahal tidak.
        raise PasswordError(
            f"Password terlalu panjang (maksimal {PASSWORD_MAX_BYTES} byte).")


def hash_password(password: str) -> str:
    validate(password)
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("ascii")


def verify_password(password: str, hashed: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), hashed.encode("ascii"))
    except (ValueError, TypeError):
        return False


#: Hash palsu yang valid secara struktur, dipakai saat email tidak ditemukan.
#: Tanpa ini, login untuk email yang tidak ada akan membalas jauh lebih cepat
#: daripada email yang ada -- selisih waktunya cukup untuk menebak email mana
#: yang terdaftar. Ini mitigasi timing attack, bukan hiasan.
DUMMY_HASH = bcrypt.hashpw(b"pembanding-waktu", bcrypt.gensalt()).decode("ascii")

"""Token sesi. Yang disimpan ke database adalah HASH-nya, bukan tokennya.

Prinsipnya sama dengan password: kalau isi tabel `sessions` bocor, nilai di
dalamnya tidak dapat dipakai untuk masuk. Token asli hanya pernah ada di dua
tempat -- respons login, dan cookie di browser user.

Dipakai SHA-256 (bukan bcrypt) karena token sudah 32 byte acak dari
secrets.token_urlsafe: tidak dapat ditebak dengan brute force, jadi hash lambat
tidak memberi tambahan keamanan dan hanya memperlambat setiap muat halaman.
"""
from __future__ import annotations

import hashlib
import secrets

TOKEN_BYTES = 32


def new_token() -> str:
    return secrets.token_urlsafe(TOKEN_BYTES)


def token_hash(token: str) -> str:
    """-> 64 karakter heksadesimal, cocok dengan kolom sessions.id CHAR(64)."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()

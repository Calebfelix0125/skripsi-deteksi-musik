"""Koneksi PostgreSQL. Raw SQL, tanpa ORM.

Alasan tanpa ORM: skema database sudah ditulis lengkap di db/001_initial_schema.sql
dan itulah sumber kebenarannya. Menambahkan model ORM berarti menulis skema yang
sama dua kali, lalu keduanya berpotensi tidak sinkron. Query di sini juga bisa
langsung disalin ke bab implementasi skripsi.
"""
from __future__ import annotations

from contextlib import contextmanager

from psycopg_pool import ConnectionPool

from api.config import database_url

_POOL: ConnectionPool | None = None


def init_pool() -> ConnectionPool:
    """Dipanggil sekali saat startup. Gagal keras kalau database tak terjangkau."""
    global _POOL
    if _POOL is None:
        _POOL = ConnectionPool(database_url(), min_size=1, max_size=8, open=True)
        _POOL.wait(timeout=10.0)   # fail loud di startup, bukan di request pertama
    return _POOL


def close_pool() -> None:
    global _POOL
    if _POOL is not None:
        _POOL.close()
        _POOL = None


@contextmanager
def db():
    """Satu koneksi per blok. Commit otomatis kalau tidak ada exception,
    rollback kalau ada -- psycopg mengurusnya lewat context manager koneksi."""
    if _POOL is None:
        raise RuntimeError("Pool database belum di-init. Panggil init_pool() saat startup.")
    with _POOL.connection() as conn:
        yield conn

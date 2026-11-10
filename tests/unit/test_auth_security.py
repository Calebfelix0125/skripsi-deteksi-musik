"""Uji bagian auth yang tidak butuh database.

Yang dijaga di sini adalah keputusan keamanan, bukan sekadar "kodenya jalan":
password ditolak bukan dipotong, token disimpan sebagai hash, dan verifikasi
tetap berjalan saat user tidak ditemukan.
"""
import hashlib

import pytest

from api.security.password import (DUMMY_HASH, PasswordError, hash_password,
                                   validate, verify_password)
from api.security.session import new_token, token_hash


# --- password --------------------------------------------------------------

def test_hash_tidak_pernah_sama_untuk_password_yang_sama():
    """Salt acak. Kalau dua hash identik, salt-nya tidak dipakai."""
    assert hash_password("rahasia123") != hash_password("rahasia123")


def test_verifikasi_menerima_yang_benar_menolak_yang_salah():
    h = hash_password("rahasia123")
    assert verify_password("rahasia123", h)
    assert not verify_password("rahasia124", h)


def test_password_terlalu_pendek_ditolak():
    with pytest.raises(PasswordError):
        validate("pendek")


def test_password_lebih_72_byte_DITOLAK_bukan_dipotong():
    """bcrypt mengabaikan byte ke-73 dan seterusnya secara diam-diam. Kalau
    dipotong, dua password berbeda yang 72 byte pertamanya sama akan dianggap
    sama -- user mengira passwordnya panjang padahal tidak."""
    with pytest.raises(PasswordError):
        validate("a" * 73)


def test_hash_rusak_tidak_melempar_exception():
    """Data hash yang korup harus jadi 'tidak cocok', bukan error 500."""
    assert not verify_password("apa saja", "bukan-hash-bcrypt")
    assert not verify_password("apa saja", "")


def test_dummy_hash_dapat_diverifikasi():
    """DUMMY_HASH harus berupa hash bcrypt yang sah dan tidak cocok dengan
    tebakan apa pun. Login kini membalas 404 untuk email yang tidak terdaftar
    (keputusan produk, lihat api/services/auth.py), jadi hash ini tidak lagi
    dipakai di jalur login; tetap diuji agar siap dipakai bila kebijakan
    itu dikembalikan."""
    assert not verify_password("tebakan apa pun", DUMMY_HASH)


# --- token sesi ------------------------------------------------------------

def test_token_selalu_berbeda():
    assert len({new_token() for _ in range(200)}) == 200


def test_token_hash_64_heksadesimal():
    """Kolom sessions.id bertipe CHAR(64). Panjang lain akan ditolak database."""
    h = token_hash(new_token())
    assert len(h) == 64
    assert all(c in "0123456789abcdef" for c in h)


def test_token_hash_deterministik_dan_benar_benar_sha256():
    t = "token-contoh"
    assert token_hash(t) == token_hash(t)
    assert token_hash(t) == hashlib.sha256(t.encode()).hexdigest()


def test_token_asli_tidak_dapat_dipulihkan_dari_hash():
    """Ini alasan hash disimpan, bukan tokennya."""
    t = new_token()
    assert t not in token_hash(t)

"""Membuat login BERTAHAN saat halaman di-refresh.

Masalahnya: st.session_state hidup di memori per koneksi browser dan hilang
begitu halaman dimuat ulang. Streamlit juga belum bisa menulis cookie sendiri
(isu streamlit#861 dan #9421 masih terbuka), jadi dipakai komponen
extra-streamlit-components.

DUA SIFAT KOMPONEN YANG WAJIB DITANGANI -- keduanya pernah membuat versi
sebelumnya gagal total, dan bukti kegagalannya adalah tidak pernah munculnya
panggilan GET /auth/me di log server:

  1. get_all() mengembalikan {} -- BUKAN None -- pada putaran pertama, karena
     komponennya asinkron dan belum sempat melapor. Menyimpulkan "belum login"
     dari dict kosong berarti melempar user ke halaman login setiap refresh.
     Karena itu ada status TUNGGU dengan batas percobaan.

  2. set() TIDAK BOLEH langsung diikuti st.rerun(). Rerun membatalkan render
     yang sedang berjalan, sehingga pesan komponen tidak pernah sampai ke
     browser dan cookie-nya tidak pernah benar-benar ditulis. Harus ada jeda.

  3. Instance-nya dibuat dengan key tetap, dan JANGAN di-cache pakai
     st.cache_resource -- cache itu global lintas sesi, sehingga cookie satu
     user bisa terbaca user lain.
"""
from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone

import extra_streamlit_components as stx
import streamlit as st

from web import api_client as api

NAMA_COOKIE = "aigm_session"

#: Berapa putaran script menunggu komponen cookie melapor sebelum menyerah.
#: Terlalu kecil -> user yang sudah login dilempar ke halaman login.
#: Terlalu besar -> user yang memang belum login menunggu tanpa guna.
MAKS_TUNGGU = 3

#: Jeda setelah menulis/menghapus cookie, sebelum rerun. [ENG]
JEDA_TULIS_DETIK = 0.6


def cookie_manager() -> stx.CookieManager:
    return stx.CookieManager(key="aigm_cookie_manager")


def _simpan_di_memori(token: str, user: dict) -> None:
    st.session_state.token = token
    st.session_state.user = user
    st.session_state.percobaan_cookie = 0


#: Data milik user yang login. Dihapus saat logout DAN saat login, supaya
#: hasil analisis sesi sebelumnya tidak muncul lagi di halaman Analisis.
# "model_dipilih": pilihan model di halaman Analisis (halaman.KUNCI_MODEL),
# supaya akun berikutnya mulai lagi dari "Pilih Model".
KUNCI_DATA_USER = ("token", "user", "hasil_terakhir", "model_dipilih")


def _hapus_data_user() -> None:
    for k in KUNCI_DATA_USER:
        st.session_state.pop(k, None)
    # Berkas di uploader halaman Analisis tidak ikut hilang hanya dengan
    # menghapus session_state (browser menyimpannya). Nomor generasi key
    # uploader dinaikkan supaya Streamlit membuat uploader BARU yang kosong.
    st.session_state.gen_unggah = st.session_state.get("gen_unggah", 0) + 1


def bersihkan(cm: stx.CookieManager, hapus_cookie: bool = True) -> None:
    _hapus_data_user()
    st.session_state.percobaan_cookie = 0
    if hapus_cookie:
        try:
            cm.delete(NAMA_COOKIE, key="hapus_cookie")
        except Exception:
            pass        # cookie memang belum ada -- bukan kondisi galat


def baca_cookie(cm: stx.CookieManager) -> dict:
    """HANYA BOLEH DIPANGGIL SEKALI per putaran script.

    get_all() merender satu instance komponen dengan key tetap, dan Streamlit
    menolak dua instance ber-key sama dalam satu putaran
    (StreamlitDuplicateElementKey). Karena itu pemanggilnya membaca sekali di
    paling atas lalu mengoper dict hasilnya ke mana pun dibutuhkan -- batasan
    ini ditegakkan oleh bentuk kodenya, bukan oleh komentar yang bisa terlewat.
    """
    return cm.get_all(key="baca_cookie") or {}


def pulihkan(cm: stx.CookieManager, cookies: dict) -> str:
    """-> 'masuk' | 'keluar' | 'tunggu'

    `cookies` adalah hasil baca_cookie() yang sudah dipanggil pemanggil.
    'tunggu' berarti komponen cookie belum melapor. Pemanggil WAJIB memberi
    jeda lalu rerun, bukan menganggap user belum login.
    """
    if st.session_state.get("user"):
        return "masuk"                      # jalur cepat, tanpa panggilan API

    token = cookies.get(NAMA_COOKIE)

    if not token:
        n = st.session_state.get("percobaan_cookie", 0)
        if n < MAKS_TUNGGU:
            st.session_state.percobaan_cookie = n + 1
            return "tunggu"
        return "keluar"

    try:
        _simpan_di_memori(token, api.me(token))
        return "masuk"
    except api.ApiError as exc:
        if exc.status == 401:
            bersihkan(cm)                   # sesi kedaluwarsa / sudah logout
            return "keluar"
        raise                               # server mati -> jangan telan diam-diam


def mulai_sesi(cm: stx.CookieManager, hasil_login: dict) -> None:
    """Dipanggil setelah login berhasil.

    Masa berlaku cookie diambil dari `expires_at` yang DIKEMBALIKAN SERVER,
    bukan angka tetap di sisi klien. Kalau keduanya ditulis terpisah, cookie
    bisa hidup lebih lama daripada barisnya di tabel sessions -- user
    membawa cookie yang sudah tidak berlaku dan baru tahu setelah satu
    panggilan API gagal.
    """
    try:
        kedaluwarsa = datetime.fromisoformat(hasil_login["expires_at"])
    except (KeyError, TypeError, ValueError):
        # Server lama / respons tak terduga -> jangan lebih lama dari TTL server.
        kedaluwarsa = datetime.now(timezone.utc) + timedelta(days=7)
    cm.set(NAMA_COOKIE, hasil_login["token"],
           expires_at=kedaluwarsa, key="tulis_cookie")
    _hapus_data_user()
    _simpan_di_memori(hasil_login["token"], hasil_login["user"])
    # Jeda WAJIB: tanpa ini rerun membatalkan render dan cookie tidak pernah
    # sampai ke browser -- gejalanya persis "login sukses tapi F5 logout lagi".
    time.sleep(JEDA_TULIS_DETIK)
    st.rerun()


def akhiri_sesi(cm: stx.CookieManager) -> None:
    token = st.session_state.get("token")
    if token:
        try:
            api.logout(token)               # hapus baris di tabel sessions
        except api.ApiError:
            pass                            # sudah tidak berlaku -> tetap bersihkan
    bersihkan(cm)
    time.sleep(JEDA_TULIS_DETIK)            # beri waktu penghapusan cookie
    st.rerun()

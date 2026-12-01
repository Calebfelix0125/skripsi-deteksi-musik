"""UI Streamlit. Berkas ini mengurus autentikasi dan navigasi; isi tiap
halaman ada di web/halaman.py.

Jalankan dari akar repo, dengan uvicorn sudah hidup di terminal lain:

    uvicorn api.main:app --reload --port 8000       (terminal 1)
    streamlit run web/app.py                        (terminal 2)
"""
from __future__ import annotations

import time

import streamlit as st

from web import api_client as api
from web import halaman
from web import session as ses
from web import ui
from web import validasi

# initial_sidebar_state="expanded": tanpa ini Streamlit melipat sidebar
# otomatis pada jendela sempit (< ~768 px) dan menu hanya tersisa tombol ».
st.set_page_config(page_title="Deteksi Musik AI", page_icon="🎵",
                   layout="centered", initial_sidebar_state="expanded")
ui.gaya()

cm = ses.cookie_manager()
# Dibaca SEKALI di sini, lalu dioper. Memanggil baca_cookie() dua kali dalam
# satu putaran memicu StreamlitDuplicateElementKey.
cookies = ses.baca_cookie(cm)
status = ses.pulihkan(cm, cookies)


# Menu sidebar bawaan Streamlit (ikon + label, item aktif disorot).
# Halaman pertama adalah halaman default (URL akar).
def daftar_halaman() -> list:
    return [
        st.Page(halaman.analisis, title="Utama", icon=":material/graphic_eq:",
                default=True),          # halaman default: URL akar
        st.Page(halaman.riwayat, title="Riwayat", icon=":material/history:",
                url_path="riwayat"),
        st.Page(halaman.panduan, title="Panduan", icon=":material/menu_book:",
                url_path="panduan"),
        st.Page(halaman.tentang, title="Tentang", icon=":material/info:",
                url_path="tentang"),
        # st.Page(halaman.test, title="Test", icon=":material/info:",
        #                         url_path="test"),
    ]


# ---------------------------------------------------------------- memuat ----
if status == "tunggu":
    # Komponen cookie belum melapor. Beri jeda lalu jalankan ulang script.
    # Tanpa cabang ini, user yang sudah login akan dilempar ke halaman login
    # setiap kali refresh -- karena get_all() mengembalikan {} pada putaran
    # pertama, bukan None.
    #
    # Navigasi tetap DIDEKLARASIKAN (tanpa .run()) supaya Streamlit tahu
    # /panduan dsb. adalah URL yang sah; kalau tidak, refresh di halaman
    # mana pun dilempar ke halaman default.
    st.navigation(daftar_halaman(), position="hidden")
    ui.sembunyikan_sidebar()
    with st.spinner("Memeriksa sesi…"):      # tampil di popup loading global
        time.sleep(0.4)
    st.rerun()


# ----------------------------------------------------------- belum masuk ----
def _galat(slot, pesan: str | None) -> None:
    """Pesan merah kecil tepat di bawah kolom yang bermasalah."""
    if pesan:
        slot.caption(f":red[{pesan}]")


def masuk() -> None:
    st.title("🎵 Deteksi Musik AI")
    st.caption("Masuk untuk mulai menganalisis audio.")

    # Setelah pendaftaran berhasil, putaran sebelumnya menitipkan tab tujuan
    # dan pesan toast. Nilai tab harus ditulis ke session_state SEBELUM
    # st.tabs dibuat (Streamlit menolak mengubahnya setelah widget ada).
    if "tab_tujuan" in st.session_state:
        st.session_state["tab_auth"] = st.session_state.pop("tab_tujuan")
    # Key widget form Daftar diberi nomor generasi. Setelah pendaftaran
    # berhasil nomornya dinaikkan, sehingga Streamlit membuat widget BARU yang
    # kosong. Menghapus/menimpa session_state tidak cukup: browser menyimpan
    # isi form dan mengirimkannya kembali pada putaran berikutnya.
    gen = st.session_state.get("gen_daftar", 0)
    if "toast_auth" in st.session_state:
        st.toast(st.session_state.pop("toast_auth"))

    # on_change="rerun" WAJIB: tanpa itu pilihan tab hanya hidup di browser
    # dan nilai session_state["tab_auth"] diabaikan.
    tab_masuk, tab_daftar = st.tabs(["Masuk", "Daftar"], key="tab_auth",
                                    on_change="rerun")

    # ---- Masuk ---------------------------------------------------------
    # Setiap kolom punya slot kosong di bawahnya; slot diisi pesan setelah
    # tombol ditekan, sehingga pesan muncul persis di bawah kolom yang salah.
    with tab_masuk:
        with st.form("form_masuk"):
            email = st.text_input("Email", placeholder="nama@contoh.com")
            slot_email = st.empty()
            sandi = st.text_input("Password", type="password")
            slot_sandi = st.empty()
            kirim = st.form_submit_button("Masuk", use_container_width=True)
            slot_umum = st.empty()
        if kirim:
            galat = {"email": validasi.email(email),
                     "password": validasi.password(sandi, untuk_daftar=False)}
            if not any(galat.values()):
                try:
                    with st.spinner("Memeriksa akun…"):
                        hasil_login = api.login(email.strip(), sandi)
                        # Dibaca di cabang "sudah masuk" setelah rerun.
                        st.session_state["toast_masuk"] = "Berhasil Masuk. Selamat datang."
                        ses.mulai_sesi(cm, hasil_login)
                except api.ApiError as exc:
                    galat = validasi.petakan_galat_server(
                        exc.status, exc.detail, exc.fields)
            _galat(slot_email, galat.get("email"))
            _galat(slot_sandi, galat.get("password"))
            if galat.get(""):
                slot_umum.error(galat[""])

    # ---- Daftar --------------------------------------------------------
    with tab_daftar:
        with st.form("form_daftar"):
            email_b = st.text_input("Email", key=f"d_email_{gen}",
                                    placeholder="nama@contoh.com")
            slot_email_b = st.empty()
            nama_b = st.text_input("Username", key=f"d_nama_{gen}",placeholder="nama123")
            # Label + petunjuk ditulis manual (label bawaan disembunyikan)
            # supaya "Minimal 8 karakter" berada tepat di bawah tulisan
            # Password, bukan di balik ikon tanda tanya.
            with st.container(gap=None):
                st.html(
                    '<p style="margin:0;font-size:0.875rem;">Password</p>'
                    f'<p style="margin:0 0 0.4rem;font-size:0.8rem;opacity:0.65;">'
                    f'Minimal {validasi.PASSWORD_MIN} karakter</p>')
                sandi_b = st.text_input("Password", type="password", key=f"d_sandi_{gen}",
                                        label_visibility="collapsed")
            slot_sandi_b = st.empty()
            sandi_ulang = st.text_input("Konfirmasi Password", type="password",
                                        key=f"d_sandi2_{gen}")
            slot_ulang = st.empty()
            daftar = st.form_submit_button("Daftar", use_container_width=True)
            slot_umum_b = st.empty()
        if daftar:
            galat = {"email": validasi.email(email_b),
                     "password": validasi.password(sandi_b, untuk_daftar=True),
                     "ulang": validasi.password_ulang(sandi_b, sandi_ulang)}
            if not any(galat.values()):
                try:
                    with st.spinner("Mendaftarkan akun…"):
                        api.register(email_b.strip(), sandi_b, nama_b)
                    # Pesan melayang + langsung pindah ke tab Masuk.
                    st.session_state["toast_auth"] = "Akun berhasil dibuat. Silakan masuk."
                    st.session_state["tab_tujuan"] = "Masuk"
                    st.session_state["gen_daftar"] = gen + 1   # kosongkan form
                    st.rerun()
                except api.ApiError as exc:
                    galat = validasi.petakan_galat_server(
                        exc.status, exc.detail, exc.fields)
            _galat(slot_email_b, galat.get("email"))
            _galat(slot_sandi_b, galat.get("password"))
            _galat(slot_ulang, galat.get("ulang"))
            if galat.get(""):
                slot_umum_b.error(galat[""])


if status == "keluar":
    # Satu halaman tanpa menu, dan sidebar disembunyikan sepenuhnya.
    ui.sembunyikan_sidebar()
    st.navigation([st.Page(masuk, title="Masuk", url_path="masuk")],
                  position="hidden").run()
    st.stop()

# ----------------------------------------------------------- sudah masuk ----
user = st.session_state.user
nama = user.get("display_name") or user["email"]

ui.tampilkan_sidebar()
menu = st.navigation(daftar_halaman())

with st.sidebar:
    # Satu item "Akun" di bawah menu; diklik -> membuka info akun + Keluar.
    # Tampilannya disamakan dengan item navigasi lewat CSS (ui.GAYA, #7).
    with st.expander("Akun", icon=":material/account_circle:"):
        st.markdown(f"**Username**  \n{nama}")
        st.markdown(f"**Email**  \n{user['email']}")
        st.write("")                                    # jarak sebelum tombol
        if st.button("Keluar", use_container_width=True):
            ses.akhiri_sesi(cm)

for _kunci in ("toast_masuk", ui.KUNCI_TOAST):
    if _kunci in st.session_state:
        st.toast(st.session_state.pop(_kunci))

menu.run()

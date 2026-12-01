"""Isi tiap halaman setelah login. Dipanggil lewat st.navigation di app.py.

Setiap fungsi membaca token dari st.session_state -- app.py sudah menjamin
user dalam keadaan masuk sebelum halaman mana pun di sini dijalankan.
"""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from web import api_client as api
from web import ui

#: Sama dengan batas di api/security/upload.py. Diteruskan ke uploader supaya
#: teks "200MB per file" bawaan Streamlit tidak menyesatkan.
MAKS_UNGGAH_MB = 20

#: Buku panduan (A4, 8 halaman, dibuat di Canva) yang ditampilkan di halaman
#: Panduan. Untuk memperbarui, timpa berkasnya saja; kode tidak perlu diubah.
PDF_PANDUAN = Path(__file__).parent / "aset" / "manual book.pdf"

#: Lebar pemilih model di dalam kotak unggah (px). Cukup untuk teks
#: "ResNet-18 (akurasi: 95,2%)" tanpa terpotong, dan cukup sempit supaya
#: uploader di sebelahnya tetap di atas 23rem (368 px) pada lebar konten
#: normal -- di bawah itu Streamlit menumpuk tombol Upload dan teksnya.
LEBAR_PILIH_MODEL = 240

#: session_state: nama model terpilih. Tidak ada / None = user belum memilih
#: (pemilih menampilkan "Pilih Model"). Ikut dihapus saat ganti akun, lihat
#: session.KUNCI_DATA_USER.
KUNCI_MODEL = "model_dipilih"
#: session_state: status buka/tutup popover pemilih model (dikelola Streamlit
#: karena popover-nya memakai on_change="rerun").
KUNCI_POPOVER_MODEL = "pop_model"


@st.cache_data(ttl=300, show_spinner=False)
def _info_model() -> dict:
    """Daftar model + akurasinya dari server. Di-cache 5 menit: halaman ini
    dijalankan ulang pada setiap interaksi, sedangkan datanya hanya berubah
    kalau server di-restart dengan artifact lain."""
    return api.models()


def _pilihan_model() -> dict[str, str]:
    """-> {nama_model: teks Markdown}, akurasi tertinggi lebih dulu.

    Bentuk teks: "**ResNet-18** (akurasi: 95,2%)" -- nama model tebal.

    Akurasinya adalah akurasi data uji per lagu yang tercatat di metrics.json
    artifact dan dikirim server -- bukan angka yang ditulis tangan di sini,
    supaya tidak basi kalau model dilatih ulang.
    """
    info = _info_model()
    akurasi = info.get("accuracy") or {}
    nama = sorted(info["models_loaded"],
                  key=lambda n: akurasi.get(n) or 0.0, reverse=True)
    hasil = {}
    for n in nama:
        teks = f"**{ui.NAMA_MODEL_POLOS.get(n, n)}**"
        if akurasi.get(n) is not None:
            teks += f" (akurasi: {akurasi[n] * 100:.1f}%)".replace(".", ",")
        hasil[n] = teks
    return hasil


def _pilih_model(nama: str) -> None:
    """Callback tombol pilihan: simpan pilihan, lalu TUTUP popover-nya.

    Callback dijalankan sebelum script diulang, jadi status popover masih
    boleh ditulis (setelah widgetnya dibuat, Streamlit menolaknya)."""
    st.session_state[KUNCI_MODEL] = nama
    st.session_state[KUNCI_POPOVER_MODEL] = False


# ============================================================== ANALISIS ====
def analisis() -> None:
    token = st.session_state.token

    st.title("Deteksi Audiomu Disini", anchor=False)    # tanpa ikon tautan saat hover
    st.caption("Sistem Pendeteksi Musik AI Otomatis")
    # Dulu teks ini ada di balik ikon tanda tanya (help=) pada uploader.
    # Ukuran 0.95rem: sedikit di atas caption (0.875rem), di bawah teks biasa.
    st.html(f'<p style="margin:0;font-size:0.95rem;opacity:0.8;">'
            f'Unggahan berkas minimal 20 detik dan maksimal 10 menit. <br> Ukuran berkas maksimal {MAKS_UNGGAH_MB} MB.</p>')

    try:
        pilihan = _pilihan_model()
    except api.ApiError as exc:
        st.error(exc.detail)
        return

    model = st.session_state.get(KUNCI_MODEL)
    if model not in pilihan:            # belum memilih, atau model tak lagi dimuat
        model = None

    # Label ditulis manual (label uploader disembunyikan) supaya pemilih model
    # dan uploader bisa berbagi SATU kotak abu-abu: kontainer horizontal
    # ber-key "kotak_unggah" yang diberi latar lewat CSS (ui.GAYA, #10),
    # sedangkan latar bawaan dropzone dibuat transparan.
    with st.container(gap=None):
        st.html('<p style="margin:0 0 0.4rem;font-size:0.875rem;">Unggah Audio</p>')
        with st.container(key="kotak_unggah", horizontal=True,
                          vertical_alignment="center", gap="small"):
            # Pemilih model = st.popover, BUKAN st.selectbox: teks pilihan
            # selectbox tidak mendukung Markdown dan nilai terpilihnya ada di
            # dalam <input>, jadi nama model tidak bisa ditebalkan. Label
            # popover dan tombol di dalamnya mendukung **tebal**.
            with st.popover(pilihan[model] if model else ":gray[Pilih Model]",
                            key=KUNCI_POPOVER_MODEL, on_change="rerun",
                            width=LEBAR_PILIH_MODEL):
                for nama, teks in pilihan.items():
                    st.button(teks, key=f"opsi_model_{nama}", type="tertiary",
                              width="stretch", on_click=_pilih_model, args=(nama,))
            berkas = st.file_uploader(
                "Unggah Audio", type=["mp3", "wav", "flac", "m4a"],
                max_upload_size=MAKS_UNGGAH_MB, label_visibility="collapsed",
                # Generasi dinaikkan session._hapus_data_user() saat logout/login.
                key=f"unggah_{st.session_state.get('gen_unggah', 0)}")

    if berkas is not None:
        st.audio(berkas)        # pratinjau; preload diatur ui.SKRIP_AUDIO
        if st.button("Analisis sekarang", type="primary", use_container_width=True):
            if model is None:
                # Tidak ada model bawaan: user harus memilih secara sadar.
                st.warning("Pilih model terlebih dahulu sebelum menganalisis.")
            else:
                with st.spinner("Menganalisis… tahap ini bisa memakan waktu."):
                    try:
                        st.session_state.hasil_terakhir = api.analyze(
                            token, berkas.name, berkas.getvalue(), model)
                    except api.ApiError as exc:
                        st.session_state.hasil_terakhir = None
                        st.error(exc.detail)

    hasil = st.session_state.get("hasil_terakhir")
    if hasil:
        st.divider()
        inp = hasil["input"]
        st.subheader(inp["filename_original"])
        # st.caption(f"{inp['detected_format'].upper()} · {ui.durasi(inp['duration_sec'])} "
        #            f"· {inp['n_segments_analyzed']} segmen dianalisis")
        st.caption(f"Audio berhasil dideteksi selama {hasil['meta']['total_time_ms']:.0f} milidetik")
        # request_id = id analisis di server -> dipakai tautan verifikasi ahli
        ui.hasil_analisis(list(hasil["models"].values()), hasil["request_id"])

# =============================================================== RIWAYAT ====
def riwayat() -> None:
    token = st.session_state.token

    st.title("Riwayat Analisis")

    try:
        data = api.history(token, limit=50)
    except api.ApiError as exc:
        st.error(exc.detail)
        return

    if data["total"] == 0:
        st.info("Belum ada analisis. Mulai dari menu **Analisis**.")
        return

    st.caption(f"{data['total']} analisis tersimpan")

    for item in data["items"]:
        tanggal = item["created_at"][:19].replace("T", " ")
        ringkas = " · ".join(
            f"{ui.NAMA_MODEL.get(r['model_name'], r['model_name'])}: "
            f"{ui.WARNA[r['label']]} {r['probability_ai']:.0%}"
            for r in item["results"])

        with st.expander(f"**{item['filename_original']}** — {tanggal}"):
            st.caption(f"{item['detected_format'].upper()} · "
                       f"{ui.durasi(item['duration_sec'])} · "
                       f"{ui.ukuran(item['file_size_bytes'])}")
            # st.markdown(ringkas)
            # st.divider()
            ui.hasil_analisis(item["results"], item["id"])

            k1, k2 = st.columns(2)
            with k1:
                if st.button("Putar audio", key=f"putar_{item['id']}",
                             use_container_width=True):
                    try:
                        st.audio(api.history_audio(token, item["id"]))
                    except api.ApiError as exc:
                        st.error(exc.detail)
            with k2:
                if st.button("Hapus", key=f"hapus_{item['id']}",
                             use_container_width=True):
                    try:
                        api.history_delete(token, item["id"])
                        st.rerun()
                    except api.ApiError as exc:
                        st.error(exc.detail)


# =============================================================== PANDUAN ====
def panduan() -> None:
    st.title("Panduan Penggunaan")

    # st.pdf butuh paket streamlit-pdf (lihat requirements/web.txt).
    st.pdf(PDF_PANDUAN, height=1000)

#     st.caption("Langkah-langkah memakai aplikasi, dari unggah sampai membaca hasil.")

#     st.subheader("1. Siapkan berkas audio")
#     st.markdown(f"""
# - Format yang didukung: **MP3, WAV, FLAC, M4A**.
# - Durasi **20 detik sampai 10 menit**, ukuran maksimal **{MAKS_UNGGAH_MB} MB**.
# - Sistem hanya menganalisis **4 segmen × 5 detik** (20 detik pertama setelah
#   bagian hening dibuang), jadi pastikan bagian awal lagu bukan hening panjang.
# """)

#     st.subheader("2. Unggah dan analisis")
#     st.markdown("""
# 1. Buka menu **Analisis** di sidebar.
# 2. Klik **Upload** lalu pilih berkas, atau seret berkas ke kotak unggah.
# 3. Pemutar audio muncul agar berkas bisa dicek dulu sebelum dianalisis.
# 4. Klik **Analisis sekarang** dan tunggu. Proses bisa memakan beberapa
#    puluh detik karena audio dinormalisasi lebih dulu.
# 5. Untuk mengganti berkas, klik tanda **×** pada berkas lalu unggah yang baru.
# """)

#     st.subheader("3. Membaca hasil")
#     st.markdown("""
# Setiap model memberi satu kartu hasil:
#
# | Bagian | Arti |
# |---|---|
# | 🔴 **AI** / 🟢 **Manusia** | Label akhir model |
# | **Probabilitas AI** | Rata-rata probabilitas dari 4 segmen; makin mendekati 100 % makin yakin lagu dibuat AI |
# | **Ambang keputusan** | Batas probabilitas yang dipakai model untuk memutuskan label; dipilih saat validasi, bukan selalu 0,5 |
# | **Keyakinan** | *tinggi / sedang / rendah*, berdasarkan seberapa jauh probabilitas dari ambang |
#
# Kalau dua model tersedia dan labelnya **berbeda**, muncul peringatan.
# Hasil seperti itu sebaiknya tidak dijadikan kesimpulan.
# """)
#     st.warning(ui.DISCLAIMER)

#     st.subheader("4. Riwayat")
#     st.markdown("""
# - Semua analisis tersimpan otomatis di menu **Riwayat**.
# - Klik judul berkas untuk membuka detail, **Putar audio** untuk mendengar
#   ulang, dan **Hapus** untuk menghapus permanen (audio ikut terhapus).
# """)

#     st.subheader("5. Akun")
#     st.markdown("""
# - Sesi login bertahan 7 hari walaupun halaman di-refresh.
# - Klik **Keluar** di bagian bawah sidebar untuk mengakhiri sesi.
# """)


# =============================================================== TENTANG ====
def tentang() -> None:
    st.title("Tentang Web")
    # st.caption("Deteksi Musik AI — perbandingan machine learning dan deep learning.")

    st.markdown("""
Kehadiran serta perkembangan musik AI membuat telinga manusia semakin sulit membedakan musik AI dengan musik karya manusia. Perancangan web 
ini menjadi suatu upaya perlindungan dan dukungan kepada pihak yang terlibat dalam industri musik untuk terus lestari dan berkarya. 
Perancangan web ini yang juga merupakan proyek skripsi dilakukan agar pengguna dapat membedakan musik buatan AI dengan buatan manusia dengan bantuan teknologi komputasional.
Pendekatan komputasional pada perancangan web ini akan membandingkan 2 metode yang berbeda yaitu Machine Learning dan Deep Learning. Model machine 
learning yang digunakan dalam perancangan ini adalah XGBoost sedangkan model deep learning yang digunakan adalah ResNet-18. Kedua model menggunakan
representasi data yang berbeda sesuai dengan keunggulan pemrosesan masing-masing model untuk menganalisis karakter suara pada suatu audio. 
Perancangan ini melibatkan pihak Fakultas Teknologi Informasi dan Fakultas Teknik Universitas Tarumanagara.
""")

    # st.subheader("Profil")
    st.markdown("""
- **Pengembang**: Felix Nathanael (NPM 535230125)
- **Program Studi**: Teknik Informatika, Fakultas Teknologi Informasi
- **Universitas**: Universitas Tarumanagara, Jakarta
- **Dosen Pembimbing Utama**: Janson Hendryli, S.Kom., M.Kom.
- **Dosen Pembimbing Pendamping**: Dr. Meirista Wulandari, S.T., M.Eng.
""")

#     st.subheader("Model yang dibandingkan")
#     st.markdown("""
# | Model | Pendekatan | Masukan |
# |---|---|---|
# | **XGBoost** | Machine learning (gradient boosting) | 31 fitur akustik hasil ekstraksi per segmen |
# | **ResNet-18** | Deep learning (CNN) | Spektrogram log-mel per segmen |

# Keduanya dilatih dan diuji pada data yang sama: lagu AI dari dataset
# **SONICS** (Suno & Udio) dan lagu manusia dari **FMA large**, dengan jumlah
# seimbang **49.073 lagu per kelas**. Skenario pembagian data yang dipakai di
# aplikasi ini adalah **80:20** (latih : uji).
# """)

#     st.subheader("Cara kerja singkat")
#     st.markdown("""
# 1. Audio didekode ke 32 kHz mono, bagian hening di awal/akhir dibuang.
# 2. Dinormalisasi: lowpass 3.054 Hz, loudness −23 LUFS, transcode MP3 128 kbps
#    — persis seperti data latih, supaya tidak ada perbedaan perlakuan antara
#    training dan inference.
# 3. Diambil 4 segmen × 5 detik, tiap segmen diprediksi, lalu probabilitasnya
#    dirata-rata menjadi satu keputusan per lagu.
# """)

#     st.subheader("Model yang sedang dimuat server")
#     try:
#         info = api.models()
#         dimuat = info.get("models_loaded", [])
#         versi = info.get("versions", {})
#         for nama in dimuat:
#             st.markdown(f"- **{ui.NAMA_MODEL.get(nama, nama)}** — artifact `{versi.get(nama, '?')}`")
#         if "resnet18" not in dimuat:
#             st.caption("ResNet-18 belum dimuat; saat ini hasil hanya dari XGBoost.")
#         with st.expander("Konfigurasi preprocessing (dibaca dari artifact)"):
#             st.json(info.get("preprocess", {}))
#     except api.ApiError as exc:
#         st.error(exc.detail)

#     st.subheader("Batasan yang perlu diketahui")
#     st.markdown("""
# - Data latih AI seluruhnya **bervokal**, sedangkan FMA bercampur; lagu manusia
#   bervokal — terutama lagu komersial — lebih sering salah ditebak sebagai AI.
# - Model hanya mengenal gaya Suno dan Udio; generator lain belum tentu terdeteksi.
# - Genre antar kelas tidak dicocokkan, dan hanya 20 detik pertama yang dianalisis.
# """)
#     st.warning(ui.DISCLAIMER)

#     st.subheader("Teknologi")
#     st.markdown("""
# Antarmuka **Streamlit** · API **FastAPI** · basis data **PostgreSQL** ·
# pemrosesan audio **librosa / ffmpeg** · model **XGBoost** dan **PyTorch**.
# """)

def test() -> None:
    st.caption("Test")
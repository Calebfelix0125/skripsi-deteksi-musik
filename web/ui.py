"""Komponen tampilan yang dipakai halaman Analisis maupun Riwayat."""
from __future__ import annotations

import re

import streamlit as st

from web import api_client as api

WARNA = {"ai": "🔴", "real": "🟢"}
NAMA_LABEL = {"ai": "AI", "real": "Manusia"}
NAMA_MODEL = {"xgboost": "XGBoost (Akurasi: 73%)", "resnet18": "ResNet-18 (Akurasi 96%)"}
#: Nama saja, tanpa akurasi: dropdown pemilih model menempelkan akurasi yang
#: dikirim server (metrics.json artifact), bukan angka yang ditulis di sini.
NAMA_MODEL_POLOS = {"xgboost": "XGBoost", "resnet18": "ResNet-18"}
NAMA_KEYAKINAN = {"high": "tinggi", "medium": "sedang", "low": "rendah"}

DISCLAIMER = (
    "Detektor musik AI tidak reliabel di luar domain pelatihannya. "
    "Hasil ini tidak boleh dipakai sebagai bukti tunggal bahwa sebuah karya "
    "dibuat oleh AI."
)

# ---- verifikasi ahli (tautan di akhir DISCLAIMER) ---------------------------
TEKS_TAUTAN_AHLI = "Klik disini untuk verifikasi audio ini dengan ahli."
TEKS_KONFIRMASI_AHLI = (
    "Tindakan ini akan mengirim berkas audio yang Anda unggah dari email Anda "
    "ke ahli kami. Anda akan mendapatkan balasan email sesegera mungkin "
    "setelah proses verifikasi selesai."
)
TEKS_TOAST_AHLI = "Audio Anda sedang dalam proses verifikasi oleh ahli."
#: session_state: pesan toast yang ditampilkan app.py pada putaran berikutnya
#: (toast dari dalam dialog ikut hilang saat dialognya ditutup lewat rerun).
KUNCI_TOAST = "toast_umum"

#: CSS global. Selektor memakai data-testid bawaan Streamlit (diverifikasi
#: pada Streamlit 1.62); kalau Streamlit di-upgrade dan ada elemen yang
#: muncul lagi, periksa ulang nama testid-nya di DOM.
#: Isi <style>, TANPA tag. Disuntikkan ke <head> oleh SKRIP (lihat gaya()).
GAYA = """
/* 1. Bagian kanan toolbar: ikon status (orang berlari), Stop, Deploy, menu ⋮.
      JANGAN menyembunyikan stToolbar seluruhnya: tombol » untuk membuka
      kembali sidebar yang dilipat (stExpandSidebarButton) ada di dalamnya. */
[data-testid="stToolbarActions"],
[data-testid="stStatusWidget"],
[data-testid="stAppDeployButton"],
[data-testid="stMainMenu"] { display: none !important; }

/* 2. Tombol "+" (Add files) di uploader -- hanya satu berkas yang dianalisis,
      berkas diganti lewat tombol x lalu unggah ulang. */
[data-testid="stFileUploader"] button[aria-label="Add files"],
[data-testid="stFileUploader"] button[kind="borderlessIcon"] { display: none !important; }

/* 4. Toast (st.toast): di tengah atas, bukan kanan atas, dan berwarna
      hijau seperti st.success. */
[data-testid="stToastContainer"] {
    left: 50% !important;
    right: auto !important;
    transform: translateX(-50%);
    align-items: center;
}
[data-testid="stToast"] {
    background-color: #dff5e6 !important;
    color: #177233 !important;
}
[data-testid="stToast"] button { color: #177233 !important; }

/* 5. Sidebar disembunyikan HANYA saat html[data-aigm="keluar"]. Atributnya
      ditulis skrip kecil tiap putaran (lihat tandai_status), jadi elemen
      CSS/skrip yang basi dari putaran sebelumnya tidak berpengaruh.
      CATATAN: jangan tulis tanda '<' diikuti huruf di dalam GAYA/SKRIP --
      DOMPurify (SAFE_FOR_XML) akan membuang seluruh elemen skripnya. */
html[data-aigm="keluar"] [data-testid="stSidebar"],
html[data-aigm="keluar"] [data-testid="stSidebarCollapsedControl"],
html[data-aigm="keluar"] [data-testid="stExpandSidebarButton"] { display: none !important; }

/* 8. Notifikasi "Help agents write better apps" (ajakan memasang skills
      Streamlit untuk agen AI) -- tidak relevan bagi pengguna aplikasi. */
[data-testid="stSkillsNudge"],
[data-testid="stSkillsNudgeAnchor"] { display: none !important; }

/* 9. Ikon klip (tautan jangkar) yang muncul di samping judul saat hover --
      berlaku untuk st.title, st.header, st.subheader, dan heading markdown. */
[data-testid="stHeaderActionElements"] { display: none !important; }

/* 10. Kotak unggah: dropdown model (kiri) + uploader dalam SATU kotak
       abu-abu. Kontainernya ber-key "kotak_unggah" (halaman.analisis);
       latar bawaan dropzone dibuat transparan supaya tidak jadi kotak ganda,
       dan dropdown diberi latar putih seperti tombol Upload. */
.st-key-kotak_unggah {
    background: rgb(240, 242, 246);
    border-radius: 0.5rem;
    padding: 1rem;
}
.st-key-kotak_unggah [data-testid="stFileUploaderDropzone"] {
    background: transparent;
    padding: 0;
    /* bawaan: min-height 68px, sehingga tombol Upload tampak lebih tinggi
       daripada dropdown di sebelahnya. JANGAN menambah align-items: center:
       di bawah lebar 23rem uploader beralih ke tata letak kolom, dan
       perataan itu menggeser tombol/chip berkas ke tengah. */
    min-height: 0;
}
/* Pemilih model = st.popover ber-key "pop_model": tombolnya dibuat seperti
   dropdown (teks rata kiri, panah di kanan). Tombol pilihan di dalam panel
   (key "opsi_model_...") juga rata kiri. */
.st-key-pop_model button > div { width: 100%; justify-content: space-between; }
.st-key-pop_model button > div > div:first-child,
.st-key-pop_model button > div > div:first-child > span { justify-content: flex-start; }
[class*="st-key-opsi_model_"] button > div { justify-content: flex-start; }

/* 11. Tautan "verifikasi dengan ahli" di akhir kalimat disclaimer. Secara
       teknis itu st.button (harus memicu dialog konfirmasi), tetapi dibuat
       MENGALIR SEBARIS dengan teks disclaimer dan tampil sebagai tautan biru.
       Kontainernya ber-key "verif_...": semua pembungkus di dalamnya
       dijadikan inline supaya caption dan tombol menyatu jadi satu paragraf. */
[class*="st-key-verif_"] { display: block !important; }
[class*="st-key-verif_"] div,
[class*="st-key-verif_"] p,
[class*="st-key-verif_"] span,
[class*="st-key-verif_"] button {
    display: inline !important;
    width: auto !important;
}
[class*="st-key-verif_"] button {
    padding: 0; border: none; background: none;
    margin: 0 0 0 0.3em;                       /* spasi setelah "…oleh AI." */
    min-height: 0; height: auto; line-height: inherit;
    font-size: 0.875rem;                       /* = ukuran st.caption */
    color: #1a73e8;
    text-decoration: underline;
    cursor: pointer;
    vertical-align: baseline;
}
[class*="st-key-verif_"] button p { font-size: inherit; color: inherit; }
[class*="st-key-verif_"] button:hover,
[class*="st-key-verif_"] button:focus-visible { color: #0b4fb3; }

/* 3. Menu navigasi sidebar: item lebih lega dan membulat */
[data-testid="stSidebarNavLink"] {
    padding: 0.55rem 0.9rem;
    border-radius: 0.6rem;
    margin-bottom: 0.2rem;
}
[data-testid="stSidebarNavLink"] span { font-weight: 600; }

/* 7. Sidebar: garis pemisah bawaan di bawah menu dihilangkan, dan expander
      "Akun" dibuat serupa item navigasi (tanpa bingkai, label tebal). */
[data-testid="stSidebarNavSeparator"] { display: none !important; }
[data-testid="stSidebar"] [data-testid="stExpander"] details {
    border: none; background: transparent;
}
[data-testid="stSidebar"] [data-testid="stExpander"] summary {
    padding: 0.55rem 0.9rem; border-radius: 0.6rem; font-weight: 600;
    background: transparent;
    min-height: 2.875rem; align-items: center;   /* = tinggi item navigasi */
}
/* Jarak Tentang -> Akun disamakan dengan jarak antar item navigasi: padding
   atas kontainer konten sidebar (24px bawaan) dibuang. */
[data-testid="stSidebarUserContent"] { padding-top: 0 !important; }
[data-testid="stSidebar"] [data-testid="stExpander"] summary:hover {
    background: rgba(151, 166, 195, 0.15);
}
[data-testid="stSidebar"] [data-testid="stExpanderDetails"] {
    border: none; padding: 0.25rem 0.9rem 0.9rem;
}

/* 6. Popup loading global (#aigm-muat, dibuat SKRIP). Spinner bawaan
      disembunyikan; teksnya disalin ke popup. z-index di atas stHeader
      (999990) supaya bilah header ikut tertutup -- dulu bilah itu tampak
      putih di atas latar gelap saat "Memeriksa akun…". */
[data-testid="stSpinner"] { display: none !important; }
#aigm-muat {
    position: fixed; inset: 0; z-index: 2147483000;
    display: flex; align-items: center; justify-content: center;
    background: rgba(0, 0, 0, 0.35);
    opacity: 0; visibility: hidden;
    transition: opacity 0.15s ease, visibility 0.15s ease;
}
#aigm-muat.aktif { opacity: 1; visibility: visible; }
#aigm-muat .aigm-kartu {
    display: flex; flex-direction: column; align-items: center; gap: 0.7rem;
    min-width: 220px; padding: 1.4rem 2rem 1.2rem;
    background: #fff; color: #31333f; border-radius: 0.9rem;
    box-shadow: 0 8px 30px rgba(0, 0, 0, 0.25);
    font-family: "Source Sans Pro", "Source Sans 3", sans-serif;
}
#aigm-muat .aigm-ikon {
    position: relative; width: 84px; height: 64px;
    display: flex; align-items: flex-end; justify-content: center; gap: 5px;
}
/* Equalizer: 5 batang naik-turun dengan tempo berbeda. */
#aigm-muat .aigm-eq {
    width: 7px; height: 40px; border-radius: 4px;
    background: linear-gradient(#9b7be0, #5b3fa8);
    transform-origin: bottom; transform: scaleY(0.25);
    animation: aigm-eq 0.9s ease-in-out infinite;
}
#aigm-muat .aigm-eq:nth-child(1) { animation-duration: 0.80s; }
#aigm-muat .aigm-eq:nth-child(2) { animation-duration: 1.05s; animation-delay: -0.30s; }
#aigm-muat .aigm-eq:nth-child(3) { animation-duration: 0.70s; animation-delay: -0.15s; }
#aigm-muat .aigm-eq:nth-child(4) { animation-duration: 0.95s; animation-delay: -0.45s; }
#aigm-muat .aigm-eq:nth-child(5) { animation-duration: 0.85s; animation-delay: -0.60s; }
@keyframes aigm-eq {
    0%, 100% { transform: scaleY(0.25); }
    50%      { transform: scaleY(1); }
}
/* Not balok melayang naik dari atas equalizer. */
#aigm-muat .aigm-not {
    position: absolute; top: 4px; font-size: 1.15rem; line-height: 1;
    color: #7c5cc4; opacity: 0;
    animation: aigm-not 2.4s ease-in infinite;
}
#aigm-muat .aigm-not:nth-of-type(1) { left: 2px;  animation-delay: 0s; }
#aigm-muat .aigm-not:nth-of-type(2) { left: 36px; animation-delay: 0.8s; }
#aigm-muat .aigm-not:nth-of-type(3) { left: 70px; animation-delay: 1.6s; }
@keyframes aigm-not {
    0%   { transform: translateY(14px) rotate(-12deg); opacity: 0; }
    25%  { opacity: 1; }
    100% { transform: translateY(-22px) rotate(14deg); opacity: 0; }
}
#aigm-muat .aigm-teks { margin: 0; font-size: 1.05rem; }
"""


#: Satu skrip untuk dua hal, dijalankan tiap kali elemennya dirender:
#:
#: 1. Menyuntikkan GAYA ke <head> (sekali, dijaga lewat id). Kenapa bukan
#:    st.html("<style>…")? Streamlit menangani st.html yang hanya berisi
#:    <style> secara khusus (dipindah ke kontainer terpisah) dan elemen itu
#:    bisa terbuang saat putaran dipotong st.rerun() -- gejalanya toolbar
#:    Deploy muncul lagi setelah logout/refresh. <style> di <head> tidak
#:    pernah disentuh Streamlit.
#:
#: 2. Pemutar audio bawaan browser (st.audio) memakai preload="metadata":
#:    hanya beberapa detik pertama yang diunduh, dan Chrome menggambar bagian
#:    yang sudah ter-buffer itu sebagai segmen gelap pendek di awal bar.
#:    Dengan preload="auto" seluruh berkas diunduh (maks 20 MB, lokal)
#:    sehingga bar terisi seragam. Cukup ubah atributnya: load() justru
#:    membatalkan permintaan yang sedang berjalan dan permintaan ulangnya
#:    bisa ditolak 404 oleh media manager Streamlit.
#:
#: 3. Teks "20MB per file • MP3, WAV, ..." di kotak unggah adalah SATU span
#:    berisi dua simpul teks, jadi tidak bisa dipilih lewat CSS. Simpul teks
#:    "… per file" dibuang dan tanda "•" di depan daftar format dihapus.
#:
#: 4. Popup loading global (#aigm-muat): equalizer + not balok beranimasi,
#:    tampil selama putaran script berjalan atau ada st.spinner.
#:
#: String mentah (r"""): ada escape \s dan • milik regex JavaScript.
SKRIP = r"""
<script>
(function () {
  if (!document.getElementById("aigm-gaya")) {
    var el = document.createElement("style");
    el.id = "aigm-gaya";
    el.textContent = `__CSS__`;
    document.head.appendChild(el);
  }
  if (!window.__aigmMuat) {
    window.__aigmMuat = true;
    pasangPopupMuat();
  }
  if (window.__aigmPreloadAudio) return;
  window.__aigmPreloadAudio = true;
  function atur(a) {
    if (a.preload !== "auto") a.preload = "auto";
  }
  var SEL_INSTRUKSI = '[data-testid="stFileUploaderDropzoneInstructions"]';
  function rapikan(root) {
    if (!root || !root.querySelectorAll) return;
    root.querySelectorAll(SEL_INSTRUKSI + " span").forEach(function (sp) {
      Array.prototype.slice.call(sp.childNodes).forEach(function (n) {
        if (n.nodeType === 3 && n.textContent.indexOf("per file") !== -1) sp.removeChild(n);
      });
      var f = sp.firstChild;
      if (f && f.nodeType === 3) f.textContent = f.textContent.replace(/^\s*•\s*/, "");
    });
  }
  document.querySelectorAll("audio").forEach(atur);
  rapikan(document);
  new MutationObserver(function (muts) {
    muts.forEach(function (m) {
      m.addedNodes.forEach(function (n) {
        if (n.nodeType === 3) {                       // simpul teks dirender ulang
          var p = n.parentElement && n.parentElement.closest(SEL_INSTRUKSI);
          if (p) rapikan(p);
          return;
        }
        if (n.nodeType !== 1) return;
        if (n.tagName === "AUDIO") atur(n);
        else if (n.querySelectorAll) { n.querySelectorAll("audio").forEach(atur); rapikan(n); }
      });
    });
  }).observe(document.body, { childList: true, subtree: true });

  // Popup loading global. Tampil selama script Streamlit masih berjalan
  // (atribut data-test-script-state pada stApp = running/rerunRequested) ATAU
  // ada st.spinner di halaman; baru hilang setelah putaran selesai, yaitu
  // saat semua elemen halaman sudah terkirim ke browser.
  function pasangPopupMuat() {
    function buat(tag, kelas, teks) {
      var e = document.createElement(tag);
      if (kelas) e.className = kelas;
      if (teks) e.textContent = teks;
      return e;
    }
    var popup = buat("div", "aktif");             // aktif sejak awal muat
    popup.id = "aigm-muat";
    popup.setAttribute("role", "status");
    popup.setAttribute("aria-live", "polite");
    var kartu = buat("div", "aigm-kartu");
    var ikon = buat("div", "aigm-ikon");
    for (var i = 0; i !== 5; i++) ikon.appendChild(buat("span", "aigm-eq"));
    ["♪", "♫", "♬"].forEach(function (c) {
      ikon.appendChild(buat("i", "aigm-not", c));
    });
    var teks = buat("p", "aigm-teks", "Memuat…");
    kartu.appendChild(ikon);
    kartu.appendChild(teks);
    popup.appendChild(kartu);
    document.body.appendChild(popup);

    var TUNDA_TAMPIL = 120, TUNDA_SEMBUNYI = 250;   // ms, cegah kedip
    var sibukSejak = 0, diamSejak = 0;
    setInterval(function () {
      var app = document.querySelector('[data-testid="stApp"]');
      var keadaan = app ? app.getAttribute("data-test-script-state") : "initial";
      var spin = document.querySelector('[data-testid="stSpinner"]');
      var sibuk = !!spin || keadaan === "running" ||
                  keadaan === "rerunRequested" || keadaan === "initial";
      var kini = Date.now();
      if (sibuk) {
        diamSejak = 0;
        if (!sibukSejak) sibukSejak = kini;
        var pesan = (spin && spin.textContent.trim()) || "Memuat…";
        if (teks.textContent !== pesan) teks.textContent = pesan;
        if (spin || kini - sibukSejak >= TUNDA_TAMPIL) popup.classList.add("aktif");
      } else {
        sibukSejak = 0;
        if (!diamSejak) diamSejak = kini;
        if (kini - diamSejak >= TUNDA_SEMBUNYI) popup.classList.remove("aktif");
      }
    }, 60);
  }
})();
</script>
"""


def gaya() -> None:
    """Panggil sekali per putaran, tepat setelah st.set_page_config."""
    html = SKRIP.replace("__CSS__", GAYA)
    # Lihat CATATAN di GAYA: pola ini membuat DOMPurify membuang skripnya.
    isi = html.strip()[len("<script>"):-len("</script>")]
    assert not _POLA_TERLARANG.search(isi), \
        "GAYA/SKRIP mengandung '<' diikuti huruf, '/' atau '!'"
    st.html(html, unsafe_allow_javascript=True)


_POLA_TERLARANG = re.compile(r"<[/\w!]")


def tandai_status(status: str) -> None:
    """Tulis <html data-aigm="masuk|keluar">. Dipanggil SETIAP putaran.

    Kenapa skrip, bukan sekadar st.html(<style>): setelah logout/login,
    st.rerun() memotong putaran sebelum selesai sehingga elemen lamanya
    (termasuk <style> penyembunyi sidebar) bisa tertinggal di DOM dan terus
    berlaku -- gejalanya sidebar hilang total di halaman utama. Skrip basi
    tidak dieksekusi ulang, jadi nilai atribut selalu dari putaran terbaru.
    """
    assert status in ("masuk", "keluar")
    st.html(f"<script>document.documentElement.dataset.aigm = '{status}';</script>",
            unsafe_allow_javascript=True)


def sembunyikan_sidebar() -> None:
    """Panggil pada putaran yang statusnya belum 'masuk'."""
    tandai_status("keluar")


def tampilkan_sidebar() -> None:
    """Panggil pada putaran yang statusnya 'masuk'."""
    tandai_status("masuk")



def durasi(detik: float) -> str:
    m, d = divmod(int(detik), 60)
    return f"{m}:{d:02d}"


def ukuran(byte: int) -> str:
    return f"{byte / 1_048_576:.1f} MB"


def kartu_model(hasil: dict) -> None:
    """`hasil` berisi kunci: model_name/name, label, probability_ai,
    confidence_band, threshold_used."""
    nama = hasil.get("model_name") or hasil.get("name")
    label = hasil["label"]
    p = float(hasil["probability_ai"])
    thr = float(hasil["threshold_used"])

    st.markdown(f"Hasil Deteksi")
    st.markdown(f"**{NAMA_MODEL.get(nama, nama)}**")
    st.markdown(f"### {WARNA[label]} {NAMA_LABEL[label]}")
    st.progress(min(max(p, 0.0), 1.0))
    # st.caption(f"Probabilitas AI: **{p:.1%}** · ambang keputusan {thr:.3f}")
    # st.caption(f"Keyakinan: {NAMA_KEYAKINAN[hasil['confidence_band']]}")


@st.dialog("Verifikasi dengan Ahli")
def _dialog_verifikasi(analysis_id: str) -> None:
    """Popup konfirmasi. Email baru dikirim setelah user menekan Setuju."""
    st.write(TEKS_KONFIRMASI_AHLI)
    batal, setuju = st.columns(2)
    if batal.button("Batal", key="dlg_ahli_batal", width="stretch"):
        st.rerun()                                  # menutup dialog
    if setuju.button("Setuju", key="dlg_ahli_setuju", type="primary", width="stretch"):
        with st.spinner("Mengirim audio ke ahli…"):
            try:
                api.minta_verifikasi(st.session_state.token, analysis_id)
            except api.ApiError as exc:
                st.error(exc.detail)                # dialog tetap terbuka
                return
        st.session_state[KUNCI_TOAST] = TEKS_TOAST_AHLI
        st.rerun()


def hasil_analisis(models: list[dict], analysis_id: str | None = None) -> None:
    """`analysis_id`: id analisis yang tersimpan di server. Kalau diisi, di
    akhir disclaimer muncul tautan untuk mengirim audionya ke ahli."""
    kolom = st.columns(len(models)) if models else []
    for k, m in zip(kolom, models):
        with k:
            kartu_model(m)

    label = {m["label"] for m in models}
    if len(label) > 1:
        st.warning("Kedua model **tidak sepakat**. Perlakukan hasilnya dengan hati-hati.")

    if analysis_id is None:
        st.caption(f"⚠️ {DISCLAIMER}")
        return

    # Caption + tombol dalam satu kontainer ber-key; CSS (GAYA, #11) membuat
    # keduanya mengalir sebaris sehingga tombol tampak sebagai tautan biru di
    # akhir kalimat.
    with st.container(key=f"verif_{analysis_id}", gap=None):
        st.caption(f"⚠️ {DISCLAIMER}")
        if st.button(TEKS_TAUTAN_AHLI, key=f"tautan_ahli_{analysis_id}",
                     type="tertiary"):
            _dialog_verifikasi(analysis_id)

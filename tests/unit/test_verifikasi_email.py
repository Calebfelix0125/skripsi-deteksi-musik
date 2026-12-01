"""Email verifikasi ahli: isi pesan dan penanganan konfigurasi.

Tidak ada sambungan jaringan di berkas ini -- smtplib diganti tiruan. Yang
dijaga:

1. Email user masuk ke Reply-To (bukan From), sehingga balasan ahli sampai ke
   user walaupun pengirim teknisnya kotak surat aplikasi.
2. Nama tampilan / nama berkas dari user tidak bisa menyisipkan header.
3. Tanpa konfigurasi lengkap, tidak ada sambungan yang dibuka sama sekali.
"""
import smtplib

import pytest

from api import config
from api.services import verifikasi as v

PENGIRIM = "aplikasi@contoh.com"
AHLI = "ahli@contoh.com"
AUDIO = bytes(range(256)) * 8


def _pesan(**ubah):
    arg = dict(pengirim=PENGIRIM, penerima=AHLI, nama_user="Budi Santoso",
               email_user="budi@contoh.com", nama_berkas="lagu saya.mp3",
               format_audio="mp3", data=AUDIO)
    arg.update(ubah)
    return v.susun_email(**arg)


@pytest.fixture
def smtp_siap(monkeypatch):
    monkeypatch.setattr(config, "SMTP_HOST", "smtp.gmail.com")
    monkeypatch.setattr(config, "SMTP_PORT", 587)
    monkeypatch.setattr(config, "SMTP_KEAMANAN", "starttls")
    monkeypatch.setattr(config, "SMTP_USER", PENGIRIM)
    monkeypatch.setattr(config, "SMTP_PASSWORD", "abcd efgh ijkl mnop")
    monkeypatch.setattr(config, "EMAIL_AHLI", AHLI)


class _SmtpTiruan:
    """Merekam urutan panggilan; `tolak_login` meniru App Password yang salah."""
    catatan: list = []
    tolak_login = False
    putus_saat_login = False      # Gmail kadang memutus sambungan, bukan membalas 535

    def __init__(self, host, port, timeout=None, **kw):
        type(self).catatan.append(("sambung", host, port))

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def starttls(self, context=None):
        type(self).catatan.append(("starttls",))

    def login(self, user, sandi):
        if type(self).putus_saat_login:
            raise smtplib.SMTPServerDisconnected("Connection unexpectedly closed")
        if type(self).tolak_login:
            raise smtplib.SMTPAuthenticationError(535, b"ditolak")
        type(self).catatan.append(("login", user, sandi))

    def send_message(self, msg):
        type(self).catatan.append(("kirim", msg["To"], msg["Subject"]))


@pytest.fixture
def smtp_tiruan(monkeypatch):
    _SmtpTiruan.catatan = []
    _SmtpTiruan.tolak_login = False
    _SmtpTiruan.putus_saat_login = False
    monkeypatch.setattr(smtplib, "SMTP", _SmtpTiruan)
    return _SmtpTiruan


def _dilarang_sambung(monkeypatch):
    def gagal(*a, **kw):
        raise AssertionError("tidak boleh membuka sambungan SMTP")
    monkeypatch.setattr(smtplib, "SMTP", gagal)
    monkeypatch.setattr(smtplib, "SMTP_SSL", gagal)


# ---------------------------------------------------------------- isi pesan --

def test_header_sesuai_permintaan():
    msg = _pesan()
    assert msg["Subject"] == "Verifikasi Audio Dibutuhkan"
    assert msg["To"] == AHLI
    dari = msg["From"].addresses[0]
    assert dari.addr_spec == PENGIRIM
    assert "Budi Santoso" in dari.display_name
    balas = msg["Reply-To"].addresses[0]
    assert balas.addr_spec == "budi@contoh.com"       # balasan ahli -> user


def test_audio_terlampir_utuh():
    lampiran = list(_pesan().iter_attachments())
    assert len(lampiran) == 1
    assert lampiran[0].get_content_type() == "audio/mpeg"
    assert lampiran[0].get_filename() == "lagu saya.mp3"
    assert lampiran[0].get_content() == AUDIO


def test_badan_hanya_data_pengguna():
    badan = _pesan().get_body(preferencelist=("plain",)).get_content()
    for wajib in ("Budi Santoso", "budi@contoh.com", "lagu saya.mp3"):
        assert wajib in badan
    # hasil model sengaja tidak disertakan agar ahli tidak terpengaruh
    for terlarang in ("XGBoost", "ResNet", "probabilitas", "Probabilitas"):
        assert terlarang not in badan


@pytest.mark.parametrize("fmt,mime", [("wav", "audio/wav"), ("flac", "audio/flac"),
                                      ("m4a", "audio/mp4"), ("MP3", "audio/mpeg"),
                                      ("xyz", "audio/octet-stream")])
def test_tipe_mime_mengikuti_format(fmt, mime):
    lampiran = next(_pesan(format_audio=fmt).iter_attachments())
    assert lampiran.get_content_type() == mime


def test_baris_baru_tidak_bisa_menyisipkan_header():
    msg = _pesan(nama_user="Budi\r\nBcc: korban@contoh.com",
                 nama_berkas="lagu\r\nX-Jahat: ya.mp3")
    assert msg["Bcc"] is None
    assert msg["X-Jahat"] is None
    assert "\n" not in msg["From"].addresses[0].display_name
    assert "\n" not in next(msg.iter_attachments()).get_filename()


def test_tanpa_nama_tampilan_memakai_email():
    msg = _pesan(nama_user=None)
    assert "budi@contoh.com" in msg["From"].addresses[0].display_name
    assert msg["Reply-To"].addresses[0].addr_spec == "budi@contoh.com"


def test_nama_non_ascii_tetap_terbaca():
    msg = _pesan(nama_user="Żaneta Ünal", nama_berkas="música ñ.mp3")
    assert "Żaneta Ünal" in msg["From"].addresses[0].display_name
    assert next(msg.iter_attachments()).get_filename() == "música ñ.mp3"
    msg.as_bytes()                                    # dapat diserialkan


# -------------------------------------------------------------- pengiriman --

@pytest.mark.parametrize("kosong", ["SMTP_USER", "SMTP_PASSWORD", "EMAIL_AHLI"])
def test_konfigurasi_tak_lengkap_503_tanpa_sambungan(smtp_siap, monkeypatch,
                                                     tmp_path, kosong):
    monkeypatch.setattr(config, kosong, None)
    _dilarang_sambung(monkeypatch)
    berkas = tmp_path / "a.mp3"
    berkas.write_bytes(AUDIO)
    with pytest.raises(v.VerifikasiError) as galat:
        v.kirim_audio(nama_user="Budi", email_user="budi@contoh.com",
                      path=berkas, nama_berkas="a.mp3", format_audio="mp3")
    assert galat.value.status_code == 503


def test_tanpa_enkripsi_hanya_ke_localhost(smtp_siap, monkeypatch):
    monkeypatch.setattr(config, "SMTP_KEAMANAN", "none")       # host = gmail
    _dilarang_sambung(monkeypatch)
    with pytest.raises(v.VerifikasiError) as galat:
        v.kirim(_pesan())
    assert galat.value.status_code == 503


def test_urutan_starttls_login_kirim(smtp_siap, smtp_tiruan, tmp_path):
    berkas = tmp_path / "a.mp3"
    berkas.write_bytes(AUDIO)
    v.kirim_audio(nama_user="Budi", email_user="budi@contoh.com",
                  path=berkas, nama_berkas="a.mp3", format_audio="mp3")
    assert smtp_tiruan.catatan == [
        ("sambung", "smtp.gmail.com", 587),
        ("starttls",),
        # spasi App Password Google dibuang sebelum login
        ("login", PENGIRIM, "abcdefghijklmnop"),
        ("kirim", AHLI, "Verifikasi Audio Dibutuhkan"),
    ]


def test_tanpa_enkripsi_ke_localhost_tidak_starttls(smtp_siap, smtp_tiruan, monkeypatch):
    monkeypatch.setattr(config, "SMTP_HOST", "127.0.0.1")
    monkeypatch.setattr(config, "SMTP_PORT", 2525)
    monkeypatch.setattr(config, "SMTP_KEAMANAN", "none")
    v.kirim(_pesan())
    langkah = [c[0] for c in smtp_tiruan.catatan]
    assert langkah == ["sambung", "login", "kirim"]
    # sandi non-Gmail tidak diubah
    assert smtp_tiruan.catatan[1] == ("login", PENGIRIM, "abcd efgh ijkl mnop")


def test_login_ditolak_menjadi_502(smtp_siap, smtp_tiruan):
    smtp_tiruan.tolak_login = True
    with pytest.raises(v.VerifikasiError) as galat:
        v.kirim(_pesan())
    assert galat.value.status_code == 502
    assert "kirim" not in [c[0] for c in smtp_tiruan.catatan]


SANDI_BUKAN_APP_PASSWORD = "Rahasia123BukanAppPass"       # 22 karakter, huruf + angka


def test_sambungan_putus_saat_login_dilaporkan_sebagai_masalah_sandi(
        smtp_siap, smtp_tiruan, monkeypatch, caplog):
    """Regresi dari kejadian nyata: password akun Google biasa di .env membuat
    Gmail memutus sambungan di tengah AUTH. Dulu itu tercatat sebagai gangguan
    jaringan ("coba lagi"); sekarang log menunjuk ke App Password."""
    monkeypatch.setattr(config, "SMTP_PASSWORD", SANDI_BUKAN_APP_PASSWORD)
    smtp_tiruan.putus_saat_login = True
    with caplog.at_level("ERROR"), pytest.raises(v.VerifikasiError) as galat:
        v.kirim(_pesan())
    assert galat.value.status_code == 502
    assert "ditolak" in str(galat.value)
    assert "App Password" in caplog.text
    assert "apppasswords" in caplog.text
    assert SANDI_BUKAN_APP_PASSWORD not in caplog.text       # sandi tidak bocor ke log
    assert "kirim" not in [c[0] for c in smtp_tiruan.catatan]


def test_petunjuk_sandi_mengikuti_bentuknya(smtp_siap, monkeypatch):
    assert "tidak berbentuk App Password" not in v._petunjuk_sandi()   # 16 huruf: wajar
    monkeypatch.setattr(config, "SMTP_PASSWORD", SANDI_BUKAN_APP_PASSWORD)
    assert "tidak berbentuk App Password" in v._petunjuk_sandi()
    monkeypatch.setattr(config, "SMTP_HOST", "mail.contoh.com")        # bukan Gmail
    assert "tidak berbentuk App Password" not in v._petunjuk_sandi()


def test_login_535_juga_mencatat_petunjuk_tanpa_sandi(smtp_siap, smtp_tiruan, caplog):
    smtp_tiruan.tolak_login = True
    with caplog.at_level("ERROR"), pytest.raises(v.VerifikasiError):
        v.kirim(_pesan())
    assert "Login SMTP gagal" in caplog.text
    assert "abcdefghijklmnop" not in caplog.text and "abcd efgh" not in caplog.text

"""Kirim audio hasil analisis ke ahli lewat email (SMTP).

Alurnya: user menekan tautan "verifikasi dengan ahli" di kartu hasil ->
POST /api/v1/history/{id}/verify -> berkas audionya (yang sudah tersimpan di
server saat dianalisis) dilampirkan ke satu email untuk ahli.

SIAPA PENGIRIMNYA. Email dikirim dari SATU kotak surat milik aplikasi
(SMTP_USER), bukan dari alamat user: aplikasi tidak punya login email user,
dan Gmail menimpa alamat From dengan akun yang login. Yang membuatnya terasa
"dari user": nama pengirim memuat nama user, dan Reply-To berisi email user,
sehingga tombol Balas di kotak masuk ahli langsung mengarah ke user.

Berkas ini sengaja TIDAK menyentuh database: pemanggil (route) yang mengambil
berkasnya lewat services.history.berkas_audio, tempat kepemilikan dicek.
"""
from __future__ import annotations

import logging
import re
import smtplib
import ssl
from email.headerregistry import Address
from email.message import EmailMessage
from pathlib import Path

from api import config

_LOG = logging.getLogger(__name__)

SUBJEK = "Verifikasi Audio Dibutuhkan"

#: detected_format (lihat ALLOWED_EXT di api/security/upload.py) -> subtipe MIME.
_SUBTIPE_AUDIO = {"mp3": "mpeg", "wav": "wav", "flac": "flac", "m4a": "mp4"}

_LOOPBACK = {"localhost", "127.0.0.1", "::1"}

#: Batas waktu satu sambungan SMTP. Mengunggah lampiran 20 MB lewat koneksi
#: rumahan bisa memakan puluhan detik.
BATAS_WAKTU_DETIK = 120


class VerifikasiError(RuntimeError):
    def __init__(self, message: str, status_code: int = 502):
        super().__init__(message)
        self.status_code = status_code


def _satu_baris(teks: str | None) -> str:
    """Buang karakter kontrol (termasuk CR/LF). Nama tampilan dan nama berkas
    berasal dari user dan masuk ke HEADER email; baris baru di sana adalah
    cara klasik menyisipkan header tambahan (header injection)."""
    return re.sub(r"[\x00-\x1f\x7f]+", " ", teks or "").strip()


def _alamat(nama: str, email: str) -> Address:
    return Address(display_name=nama, addr_spec=email)


def susun_email(*, pengirim: str, penerima: str, nama_user: str | None,
                email_user: str, nama_berkas: str, format_audio: str,
                data: bytes) -> EmailMessage:
    """Fungsi murni (tanpa jaringan) supaya isi emailnya bisa diuji.

    Badan email hanya memuat data pengguna (nama, email, nama berkas) --
    hasil model SENGAJA tidak disertakan agar penilaian ahli tidak
    terpengaruh oleh tebakan model.
    """
    nama_user = _satu_baris(nama_user) or email_user
    nama_berkas = _satu_baris(nama_berkas) or f"audio.{format_audio}"

    msg = EmailMessage()
    msg["From"] = _alamat(f"{nama_user} via Deteksi Musik AI", pengirim)
    msg["To"] = penerima
    msg["Reply-To"] = _alamat(nama_user, email_user)
    msg["Subject"] = SUBJEK
    msg.set_content(
        "Seorang pengguna Deteksi Musik AI meminta verifikasi ahli untuk "
        "audio terlampir.\n"
        "\n"
        f"Username : {nama_user}\n"
        f"Email    : {email_user}\n"
        f"Berkas   : {nama_berkas}\n"
        "\n"
        "Balas email ini untuk mengirim hasil verifikasi langsung ke "
        "pengguna tersebut.\n"
    )
    msg.add_attachment(
        data, maintype="audio",
        subtype=_SUBTIPE_AUDIO.get(format_audio.lower(), "octet-stream"),
        filename=nama_berkas)
    return msg


def _sandi() -> str:
    """Google menampilkan App Password sebagai 4 kelompok berspasi
    ("abcd efgh ijkl mnop"). Spasinya bukan bagian dari sandi; dibuang supaya
    menyalin apa adanya ke .env tetap bekerja."""
    sandi = config.SMTP_PASSWORD or ""
    return sandi.replace(" ", "") if config.SMTP_HOST.endswith("gmail.com") else sandi


class _LoginDitolak(Exception):
    """Login gagal tanpa balasan 535 (sambungan diputus server saat AUTH)."""


def _petunjuk_sandi() -> str:
    """Petunjuk untuk log server. Hanya BENTUK sandi yang diperiksa; isinya
    tidak pernah ditulis ke log."""
    if (config.SMTP_HOST.endswith("gmail.com")
            and not re.fullmatch(r"[a-z]{16}", _sandi())):
        return ("SMTP_PASSWORD di .env tidak berbentuk App Password Google "
                "(16 huruf kecil). Password akun Google biasa TIDAK diterima "
                "untuk SMTP: aktifkan Verifikasi 2 Langkah, buat App Password "
                "di https://myaccount.google.com/apppasswords, isi ke "
                "SMTP_PASSWORD, lalu jalankan ulang API.")
    return ("Periksa SMTP_USER dan SMTP_PASSWORD di .env; App Password yang "
            "dicabut atau salah ketik juga ditolak.")


def kirim(msg: EmailMessage) -> None:
    host, port, mode = config.SMTP_HOST, config.SMTP_PORT, config.SMTP_KEAMANAN
    if mode not in ("starttls", "ssl", "none"):
        raise VerifikasiError("Fitur verifikasi ahli belum dikonfigurasi di server.", 503)
    if mode == "none" and host not in _LOOPBACK:
        # Tanpa enkripsi, sandi akun pengirim lewat jaringan sebagai teks biasa.
        # Hanya diizinkan ke mesin sendiri (server SMTP tiruan saat pengujian).
        _LOG.error("SMTP_KEAMANAN=none hanya boleh dipakai ke localhost, bukan %s", host)
        raise VerifikasiError("Fitur verifikasi ahli belum dikonfigurasi di server.", 503)

    try:
        if mode == "ssl":
            smtp = smtplib.SMTP_SSL(host, port, timeout=BATAS_WAKTU_DETIK,
                                    context=ssl.create_default_context())
        else:
            smtp = smtplib.SMTP(host, port, timeout=BATAS_WAKTU_DETIK)
        with smtp:
            if mode == "starttls":
                smtp.starttls(context=ssl.create_default_context())
            try:
                smtp.login(config.SMTP_USER, _sandi())
            except smtplib.SMTPServerDisconnected as exc:
                # Gmail tidak selalu membalas 535 untuk sandi yang salah:
                # kadang sambungannya langsung diputus di tengah AUTH. Tanpa
                # cabang ini gejalanya tampak seperti gangguan jaringan.
                raise _LoginDitolak("server memutus sambungan saat login") from exc
            smtp.send_message(msg)
    except (smtplib.SMTPAuthenticationError, _LoginDitolak) as exc:
        # Rinciannya ke log server, bukan ke layar user. Sandinya TIDAK dicatat.
        _LOG.error("Login SMTP gagal untuk %s (%s). %s", config.SMTP_USER,
                   type(exc.__cause__ or exc).__name__, _petunjuk_sandi())
        raise VerifikasiError(
            "Email gagal dikirim: akun pengirim ditolak oleh server email.") from exc
    except (smtplib.SMTPException, OSError) as exc:
        _LOG.exception("Pengiriman email verifikasi gagal")
        raise VerifikasiError(
            "Email gagal dikirim. Coba lagi beberapa saat lagi.") from exc


def kirim_audio(*, nama_user: str | None, email_user: str, path: str | Path,
                nama_berkas: str, format_audio: str) -> None:
    """Lampirkan berkas di `path` dan kirim ke ahli. Melempar VerifikasiError."""
    if not (config.SMTP_USER and config.SMTP_PASSWORD and config.EMAIL_AHLI):
        raise VerifikasiError("Fitur verifikasi ahli belum dikonfigurasi di server.", 503)

    msg = susun_email(
        pengirim=config.SMTP_USER, penerima=config.EMAIL_AHLI,
        nama_user=nama_user, email_user=email_user, nama_berkas=nama_berkas,
        format_audio=format_audio, data=Path(path).read_bytes())
    kirim(msg)

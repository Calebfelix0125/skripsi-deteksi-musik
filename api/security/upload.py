"""Validasi upload — proporsional untuk prototipe, tidak berlebihan."""
from __future__ import annotations

import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path

ALLOWED_EXT = {".mp3", ".wav", ".flac", ".m4a"}
MAX_BYTES = 20 * 1024 * 1024        # 20 MB; samakan dengan MAKS_UNGGAH_MB di web/halaman.py
MAX_DURATION_SEC = 600              # 10 menit
MIN_DURATION_SEC = 20               # = window analisis


class UploadError(ValueError):
    def __init__(self, message: str, status_code: int = 422):
        super().__init__(message)
        self.status_code = status_code


def validate_extension(filename: str) -> str:
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXT:
        raise UploadError(f"Ekstensi tidak didukung: {ext}", 415)
    return ext


def save_temp(stream, ext: str, tmp_dir: str | Path | None = None) -> Path:
    """Nama berkas SELALU UUID, tidak pernah nama asli dari user.
    Ini menutup path traversal secara struktural, bukan dengan sanitasi string.
    Batas ukuran ditegakkan SAAT streaming, bukan setelah berkas penuh di memori.
    """
    d = Path(tmp_dir or tempfile.gettempdir()) / "aigm_uploads"
    d.mkdir(parents=True, exist_ok=True)
    dest = d / f"{uuid.uuid4().hex}{ext}"
    written = 0
    with open(dest, "wb") as fh:
        while chunk := stream.read(1 << 20):
            written += len(chunk)
            if written > MAX_BYTES:
                fh.close(); dest.unlink(missing_ok=True)
                raise UploadError(f"Berkas melebihi {MAX_BYTES // 1024 // 1024} MB", 413)
            fh.write(chunk)
    return dest


def verify_audio(path: Path) -> dict:
    """Cek tipe SEBENARNYA via ffprobe. JANGAN percaya header Content-Type."""
    exe = shutil.which("ffprobe")
    if exe is None:
        raise UploadError("ffprobe tidak tersedia di server", 500)
    cmd = [exe, "-v", "error", "-show_entries",
           "format=duration:stream=codec_type", "-of", "default=nw=1", str(path)]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=True)
    except Exception:
        raise UploadError("Berkas tidak dapat dibaca sebagai audio", 422)
    if "codec_type=audio" not in res.stdout:
        raise UploadError("Tidak ada stream audio di dalam berkas", 415)
    dur = next((float(l.split("=")[1]) for l in res.stdout.splitlines()
                if l.startswith("duration=")), 0.0)
    if dur > MAX_DURATION_SEC:
        raise UploadError(f"Durasi melebihi {MAX_DURATION_SEC // 60} menit", 413)
    if dur < MIN_DURATION_SEC:
        raise UploadError(f"Durasi minimal {MIN_DURATION_SEC} detik", 422)
    return {"duration_sec": dur}


def cleanup(path: Path) -> None:
    Path(path).unlink(missing_ok=True)


def simpan_permanen(tmp: Path, tujuan_dir: str | Path) -> tuple[str, int]:
    """Pindahkan berkas sementara ke penyimpanan permanen.

    -> (storage_key, ukuran_byte)

    `storage_key` adalah NAMA BERKAS SAJA, bukan path. Yang tersimpan di
    database hanya nama itu; direktorinya berasal dari konfigurasi server.
    Dengan begitu isi database tidak pernah bisa mengarahkan pembacaan berkas
    ke luar direktori penyimpanan, walau seandainya isinya dirusak.
    """
    d = Path(tujuan_dir)
    d.mkdir(parents=True, exist_ok=True)
    tmp = Path(tmp)
    tujuan = d / tmp.name
    ukuran = tmp.stat().st_size
    shutil.move(str(tmp), str(tujuan))
    return tujuan.name, ukuran


def hapus_permanen(storage_key: str, dir_penyimpanan: str | Path) -> bool:
    """Menghapus berkas fisik. Database TIDAK melakukan ini lewat CASCADE --
    CASCADE hanya berlaku di dalam database."""
    p = Path(dir_penyimpanan) / Path(storage_key).name   # .name = anti path traversal
    if p.exists():
        p.unlink()
        return True
    return False

"""RANTAI NORMALISASI AUDIO — dipakai training DAN inference.

Fungsi `load_and_normalize()` adalah salah satu dari tiga fungsi yang menjadi
KONTRAK training-inference. Jangan pernah diimplementasikan ulang di sisi API;
import fungsi yang sama ini. Perbedaan sekecil konvensi padding STFT atau
definisi mel filterbank cukup untuk merusak prediksi tanpa memicu error.

Urutan langkah mengikuti audit:
  decode -> mono -> trim silence -> resample -> low-pass
        -> loudness normalize -> transcode seragam
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import librosa

from ml.config.schema import PreprocessConfig


def _ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe is None:
        raise RuntimeError("ffmpeg tidak ditemukan.")
    return exe


def decode(path: str | Path, target_sr: int) -> np.ndarray:
    y, _ = librosa.load(str(path), sr=target_sr, mono=True)
    return y.astype(np.float32)


def trim_silence(y: np.ndarray, top_db: float) -> np.ndarray:
    
    """Trim silence tepi dengan ambang identik untuk SEMUA berkas.
    
        Nilai 40 dB mengikuti Müller et al. (ASVspoof 2021 Workshop). Perhatikan
        posisi Müller yang lebih halus dari 'selalu trim': yang bermasalah bukan
        adanya silence, melainkan distribusinya yang timpang antar kelas. Karena
        pipeline ini juga meng-crop dari titik tengah, trim di sini terutama
        memastikan titik tengah dihitung dari konten musikal.
        """
    if y.size == 0:
        return y
    trimmed, _ = librosa.effects.trim(y, top_db=top_db)
    return trimmed if trimmed.size else y


    """Low-pass ke Nyquist bersama korpus.

    Tanpa ini, generator yang natif ber-bandwidth lebih rendah meninggalkan
    'spectral hole' yang bertahan melewati resampling -- dan pola nol itu
    sangat terlihat oleh CNN.
    """

def lowpass(y: np.ndarray, sr: int, cutoff_hz: float | None) -> np.ndarray:
    if cutoff_hz is None or cutoff_hz >= sr / 2:
        return y
    from scipy.signal import butter, sosfiltfilt

    sos = butter(5, cutoff_hz / (sr / 2), btype="low", output="sos")
    return sosfiltfilt(sos, y).astype(np.float32)

"""EBU R128 ke -23 LUFS (preseden EchoFake, AI-OpenBMAT).

Catatan jujur untuk bab pembahasan: Borzì et al. (CVPRW 2022) menunjukkan
loudness normalization SENDIRIAN tidak menghapus separasi bitrate di
ASVspoof. Perlu, tapi tidak cukup -- karena itu ada langkah transcode.
"""


def loudness_normalize(y: np.ndarray, sr: int, target_lufs: float,
                       true_peak_db: float = -2.0) -> np.ndarray:
    import pyloudnorm as pyln

    if y.size < sr // 2:
        return y
    meter = pyln.Meter(sr)
    loudness = meter.integrated_loudness(y.astype(np.float64))
    if not np.isfinite(loudness):
        return y
    out = pyln.normalize.loudness(y.astype(np.float64), loudness, target_lufs)
    peak = np.max(np.abs(out)) + 1e-12
    limit = 10 ** (true_peak_db / 20.0)
    if peak > limit:
        out = out * (limit / peak)
    return out.astype(np.float32)


def transcode_roundtrip(y: np.ndarray, sr: int, codec: str, bitrate_kbps: int) -> np.ndarray:
    """Encode lalu decode ulang melalui codec+bitrate yang SAMA untuk kedua kelas.

    Ini mengikuti pola `scripts/create_dataset/identity.py` milik Deezer:
    kelas real dilewatkan melalui jalur encode/decode yang identik dengan
    kelas AI. Kalau kelas real dibiarkan apa adanya karena 'sudah WAV', maka
    'tidak di-transcode' itu sendiri menjadi fitur pembeda.
    """
    if codec == "none":
        return y
    import soundfile as sf

    exe = _ffmpeg()
    with tempfile.TemporaryDirectory() as td:
        wav_in = Path(td) / "in.wav"
        enc = Path(td) / f"enc.{codec}"
        wav_out = Path(td) / "out.wav"
        sf.write(wav_in, y, sr, subtype="PCM_16")
        # -nostdin + stdin=DEVNULL: ffmpeg tidak membaca keyboard. Tanpa ini, tombol
        # yang ditekan di terminal (mis. Ctrl+C -> 'c') bisa ditangkap ffmpeg dan
        # memunculkan prompt "Enter command:" yang menggantung. Hasil audio sama.
        subprocess.run([exe, "-nostdin", "-v", "error", "-y", "-i", str(wav_in),
                        "-c:a", "libmp3lame" if codec == "mp3" else "aac",
                        "-b:a", f"{bitrate_kbps}k", str(enc)], check=True, timeout=120,
                       stdin=subprocess.DEVNULL)
        subprocess.run([exe, "-nostdin", "-v", "error", "-y", "-i", str(enc),
                        "-ar", str(sr), "-ac", "1", str(wav_out)], check=True, timeout=120,
                       stdin=subprocess.DEVNULL)
        out, _ = sf.read(wav_out, dtype="float32")
    return np.asarray(out, dtype=np.float32)


def load_and_normalize(path: str | Path, cfg: PreprocessConfig,
                       apply_transcode: bool = True) -> np.ndarray:
    """FUNGSI KONTRAK. Dipanggil identik oleh training dan inference."""
    y = decode(path, cfg.sample_rate)
    y = trim_silence(y, cfg.silence_trim_top_db)
    y = lowpass(y, cfg.sample_rate, cfg.lowpass_hz)
    y = loudness_normalize(y, cfg.sample_rate, cfg.loudness_target_lufs,
                           cfg.loudness_true_peak_db)
    if apply_transcode and cfg.transcode_codec != "none":
        y = transcode_roundtrip(y, cfg.sample_rate, cfg.transcode_codec,
                                cfg.transcode_bitrate_kbps)
    return y

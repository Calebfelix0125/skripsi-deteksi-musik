"""Skema konfigurasi — SATU SUMBER KEBENARAN untuk training dan inference.

Objek-objek di sini diserialisasi ke dalam model artifact. Saat inference,
konfigurasi DIBACA DARI ARTIFACT, bukan dari file YAML di server. Itulah yang
mencegah training/serving skew.

================================ PROVENANCE ==================================
Setiap nilai default di bawah diberi label:

  [LIT-DIRECT]  Nilai PERSIS yang dipakai paper yang disebut.
  [LIT-ADAPT]   Nilai diambil dari paper, TAPI pada kondisi berbeda
                (mis. sample rate lain). Bukan replikasi.
  [ENG]         Keputusan engineering. TIDAK ADA dasar literatur.
                Jangan tulis "sesuai literatur" di skripsi untuk yang ini.
  [DATA]        Diturunkan dari perhitungan atas dataset Anda sendiri.

Aturan penulisan skripsi: hanya [LIT-DIRECT] yang boleh dikutip sebagai
"mengikuti X". [LIT-ADAPT] harus ditulis "mengadaptasi X, dengan perbedaan Y".
[ENG] dan [DATA] harus ditulis sebagai keputusan Anda sendiri, dengan alasannya.
=============================================================================
"""
from __future__ import annotations

from typing import Literal, Sequence

from pydantic import BaseModel, Field, model_validator

# ---------------------------------------------------------------- preprocessing


class PreprocessConfig(BaseModel):
    """Rantai normalisasi audio. Identik di training dan inference."""

    model_config = {"frozen": True}

    # --- dekode & kanal
    sample_rate: int = 32_000            # [LIT-DIRECT] PANNs (Kong et al. 2020) memakai 32 kHz
    channels: Literal[1] = 1             # mono
    resampler: str = "soxr_hq"

    # --- pembersihan
    # [LIT-ADAPT] Müller et al. (ASVspoof 2021 Workshop) menulis "a ref db of 40".
    # librosa.effects.trim tidak punya parameter bernama `ref_db`; pembacaan yang
    # hampir pasti benar adalah top_db=40. Di skripsi tulis "40 dB (dilaporkan
    # Müller et al. sebagai threshold trim librosa)", jangan klaim nama parameternya.
    # Konteks aslinya SPEECH, bukan musik -- tidak ada panduan musik-spesifik.
    silence_trim_top_db: float = 40.0
    lowpass_hz: int | None = None        # [DATA] dari common_nyquist_hz() korpus Anda
    # [LIT-ADAPT] -23 LUFS = target EBU R128; preseden di bidang ini: EchoFake,
    # AI-OpenBMAT. Tidak ditemukan penggunaan -14 LUFS di literatur deteksi ini.
    loudness_target_lufs: float = -23.0
    loudness_true_peak_db: float = -2.0  # [LIT-ADAPT] mengikuti setting EchoFake

    # --- transcode seragam (kedua kelas melewati jalur yang sama)
    # [ENG] Codec & bitrate: TIDAK ADA nilai standar di literatur. EchoFake memakai
    # MP3 64 kbps; nilai 128 di sini dipilih sebagai kompromi antara menyeragamkan
    # jejak codec dan tidak merusak pita tinggi. Laporkan sebagai pilihan Anda,
    # dan jalankan sensitivitas (64/128/192) kalau sempat.
    transcode_codec: Literal["mp3", "aac", "none"] = "mp3"
    transcode_bitrate_kbps: int = 128

    # --- window & segmentasi
    # [DATA] 20 s dipilih dari analisis atrisi manifest Anda: pada 25 s, 12,5%
    # track SongGen gugur sementara 10 family lain 0% (seleksi berkorelasi
    # generator); pada 20 s turun ke 3,2%. TIDAK ADA paper yang menjawab 4 vs 5
    # segmen -- ini trade-off terukur, bukan temuan ilmiah.
    window_sec: float = 20.0
    segment_sec: float = 5.0
    n_segments: int = 4                  # KONSTAN untuk setiap track
    segment_overlap: float = 0.0

    # --- STFT
    n_fft: int = 1024                    # [LIT-DIRECT] PANNs: window 1024 @ 32 kHz (32 ms)
    hop_length: int = 320                # [LIT-DIRECT] PANNs: hop 320 @ 32 kHz (100 frame/detik)
    win_length: int = 1024
    # [ENG] Hann vs Hamming ekuivalen praktis. PANNs & AST memakai Hamming,
    # librosa default Hann. Jangan klaim dasar literatur untuk pilihan ini.
    window: str = "hann"
    center: bool = True

    @model_validator(mode="after")
    def _check(self) -> "PreprocessConfig":
        if abs(self.window_sec - self.segment_sec * self.n_segments) > 1e-6:
            raise ValueError(
                f"window_sec ({self.window_sec}) harus = segment_sec * n_segments "
                f"({self.segment_sec} * {self.n_segments}). Jumlah segmen WAJIB konstan "
                "agar durasi tidak bocor lewat tahap agregasi."
            )
        if self.lowpass_hz is not None and self.lowpass_hz > self.sample_rate // 2:
            raise ValueError("lowpass_hz melebihi Nyquist")
        return self

    @property
    def segment_samples(self) -> int:
        return int(round(self.segment_sec * self.sample_rate))

    @property
    def frames_per_segment(self) -> int:
        return self.segment_samples // self.hop_length + 1


class MelConfig(BaseModel):
    """Parameter log-mel untuk cabang ResNet-18."""

    model_config = {"frozen": True}

    # [LIT-ADAPT] 128 mel bin mengikuti AST (Gong et al. 2021) -- TAPI AST bekerja
    # di 16 kHz, sedangkan kita di 32 kHz. PANNs @32 kHz justru memakai 64.
    # Kombinasi "128 mel @ 32 kHz" tidak dipakai paper mana pun; ini adaptasi.
    n_mels: int = 128
    fmin: float = 50.0                   # [LIT-DIRECT] PANNs memakai fmin=50 Hz
    fmax: float | None = None            # None -> Nyquist; diselaraskan dgn lowpass_hz
    power: float = 2.0                   # [ENG] konvensi (power spectrogram)
    log_scale: bool = True               # Choi et al. 2018: satu-satunya langkah yg penting
    top_db: float = 80.0                 # [ENG] konvensi librosa


# ---------------------------------------------------------------- fitur XGBoost


class FeatureConfig(BaseModel):
    """Eksperimen dMFCC + IQR spektral: 31 dimensi per segmen.

    | Kelompok                                   | Level  | Statistik  | Dim |
    |--------------------------------------------|--------|------------|-----|
    | delta MFCC c1..c12                         | frame  | mean, std  | 24  |
    | centroid, spread, rolloff, flux            | frame  | IQR        |  4  |
    | spectral irregularity (Jensen)             | frame  | mean, std  |  2  |
    | log attack time                            | segmen | (skalar)   |  1  |

    Catatan untuk bab metodologi: mean delta-MFCC secara matematis mendekati
    nol (delta = turunan terhadap waktu, jadi rata-ratanya ~ (akhir-awal)/T).
    Informasinya ada di std. mean tetap disertakan karena diminta dan murah,
    tapi jangan heran kalau importance-nya kecil.
    """

    # extra="forbid": artifact/config lama (use_mfcc, band_edges_hz, ...) harus
    # GAGAL KERAS, bukan dimuat diam-diam dengan set fitur yang salah.
    model_config = {"frozen": True, "extra": "forbid"}

    # --- delta MFCC
    # [LIT-DIRECT] 13 MFCC lalu c0 dibuang -> 12 koefisien cepstral (konvensi
    # Davis & Mermelstein 1980; c0 hanya merepresentasikan energi/loudness,
    # yang sudah dinormalisasi -23 LUFS). Delta dihitung pada c1..c12.
    n_mfcc: int = 13
    drop_c0: bool = True
    # [ENG] lebar 9 frame (= +-4 frame, 90 ms @ hop 10 ms), default librosa.
    delta_width: int = 9
    # [ENG] filterbank MFCC sama persis dengan arm MFCC proyek asli.
    mfcc_n_mels: int = 128
    mfcc_fmin: float = 50.0

    # --- spektral
    rolloff_percent: float = 0.85        # [LIT-DIRECT] Tzanetakis & Cook (2002)

    # --- log attack time
    # [LIT-DIRECT] ambang 20% -> 90% dari maksimum envelope, mengikuti
    # definisi Peeters (2004, CUIDADO) sebagaimana diimplementasikan
    # Essentia LogAttackTime (startAttackThreshold=0.2, stopAttackThreshold=0.9).
    # [ENG] envelope = RMS per frame STFT (32 ms, hop 10 ms), dihitung per
    # segmen 5 detik -> resolusi waktu 10 ms, LAT minimum = log10(0.01) = -2.
    lat_start_threshold: float = 0.2
    lat_stop_threshold: float = 0.9

    # --- agregasi per kelompok
    dmfcc_aggregations: Sequence[str] = ("mean", "std")
    spectral_aggregations: Sequence[str] = ("iqr",)
    irregularity_aggregations: Sequence[str] = ("mean", "std")

    @model_validator(mode="after")
    def _cek(self) -> "FeatureConfig":
        if self.drop_c0 and self.n_mfcc < 2:
            raise ValueError("drop_c0=True butuh n_mfcc >= 2")
        if self.delta_width < 3 or self.delta_width % 2 == 0:
            raise ValueError("delta_width harus ganjil dan >= 3")
        if not 0 < self.lat_start_threshold < self.lat_stop_threshold <= 1:
            raise ValueError("harus 0 < lat_start_threshold < lat_stop_threshold <= 1")
        return self

    @property
    def n_dmfcc(self) -> int:
        return self.n_mfcc - 1 if self.drop_c0 else self.n_mfcc

    @property
    def n_frame_features(self) -> int:
        return self.n_dmfcc + 4 + 1      # dmfcc + 4 spektral + irregularity

    @property
    def n_features(self) -> int:
        return (self.n_dmfcc * len(self.dmfcc_aggregations)
                + 4 * len(self.spectral_aggregations)
                + len(self.irregularity_aggregations)
                + 1)                     # log attack time


# ---------------------------------------------------------------- split & model


class SplitConfig(BaseModel):
    """Seed split (dicatat di lineage). Pembagian datanya sendiri dibuat oleh
    scripts/07l_split_fitur_semua.py: acak per lagu, stratifikasi kelas."""

    model_config = {"frozen": True}

    seed: int = 42


class XGBoostConfig(BaseModel):
    model_config = {"frozen": True}

    objective: str = "binary:logistic"
    eval_metric: str = "auc"              
    n_estimators: int = 2_000        
    early_stopping_rounds: int = 50        
    learning_rate: float = 0.05      
    max_depth: int = 5        
    subsample: float = 0.8       
    colsample_bytree: float = 0.8        
    min_child_weight: float = 1.0
    reg_lambda: float = 1.0
    seed: int = 42


    # [LIT-ADAPT] AST (Gong et al. 2021) melaporkan AudioSet balanced mAP
    # 0.148 (scratch) -> 0.347 (ImageNet-pretrained), dan efeknya lebih besar
    # saat data kecil. AST adalah transformer, bukan ResNet -- arah temuannya
    # relevan, besarannya belum tentu. Palanisamy et al. (2020) mendukung
    # pretrained > random init untuk CNN standar pada audio.

class ResNetConfig(BaseModel):
    model_config = {"frozen": True}
    pretrained: bool = True
    freeze_backbone: bool = False
    # [ENG] Empat optimizer dibandingkan, masing-masing dengan LR default
    # PyTorch (Adam 1e-3, RMSprop 1e-2, SGD 1e-3, Adagrad 1e-2) dan argumen
    # lain default (SGD tanpa momentum). Lihat configs/run_resnet_<optimizer>.yaml.
    optimizer: Literal["adam", "rmsprop", "sgd", "adagrad"] = "adam"
    lr: float = 1e-3
    backbone_lr_mult: float = 0.1
    weight_decay: float = 1e-4
    batch_size: int = 32
    max_epochs: int = 3
    early_stopping_patience: int = 7       
    warmup_epochs: int = 3       
    seed: int = 42


class AggregationConfig(BaseModel):
    """Dua ambang yang BERBEDA dan tidak boleh dicampur.

    `segment_threshold` mengubah probabilitas SEGMEN jadi suara biner --
    hanya dipakai oleh majority_vote.
    `track_threshold` mengubah skor TRACK jadi keputusan akhir -- dipakai
    semua metode.

    Pada mean_prob keduanya beroperasi pada skala yang sama (probabilitas),
    tapi pada majority_vote skalanya berbeda: yang satu probabilitas, yang
    lain FRAKSI segmen. Memakai satu angka untuk keduanya adalah kesalahan
    kategori yang mudah luput.

    Keduanya DIPILIH DI VALIDASI, lalu dibekukan ke artifact.
    """

    # extra="forbid" itu WAJIB di sini, bukan gaya-gayaan. Sebelum ini,
    # AggregationConfig(threshold=0.83) diterima diam-diam lalu DIBUANG --
    # `threshold` hanyalah property baca-saja, bukan field. Akibatnya
    # threshold yang susah payah dipilih di validasi tidak pernah sampai ke
    # artifact, dan model dievaluasi pada 0.5. Tidak ada error, tidak ada
    # peringatan, dan angka di bab hasil jadi salah tanpa jejak.
    model_config = {"frozen": True, "extra": "forbid"}

    method: Literal["mean_prob", "median_prob", "majority_vote"] = "mean_prob"
    segment_threshold: float = 0.5
    track_threshold: float = 0.5

    @model_validator(mode="before")
    @classmethod
    def _terima_alias_threshold(cls, data):
        """`threshold` diterima sebagai alias masukan untuk `track_threshold`.

        Dipertahankan karena configs/experiment.yaml dan artifact lama memakai
        nama itu. Bedanya sekarang: nilainya benar-benar dipakai, dan kalau
        kedua nama diberikan dengan nilai berbeda, itu diangkat sebagai galat
        alih-alih salah satunya menang diam-diam.
        """
        if isinstance(data, dict) and "threshold" in data:
            data = dict(data)
            nilai = data.pop("threshold")
            lain = data.get("track_threshold")
            if lain is not None and float(lain) != float(nilai):
                raise ValueError(
                    f"`threshold` ({nilai}) dan `track_threshold` ({lain}) "
                    "diberikan dengan nilai berbeda. Pakai salah satu saja.")
            data["track_threshold"] = nilai
        return data

    @property
    def threshold(self) -> float:
        """Alias baca-saja untuk track_threshold (kompatibilitas)."""
        return self.track_threshold


class ExperimentConfig(BaseModel):
    """Konfigurasi lengkap satu run."""

    name: str
    preprocess: PreprocessConfig = Field(default_factory=PreprocessConfig)
    mel: MelConfig = Field(default_factory=MelConfig)
    features: FeatureConfig = Field(default_factory=FeatureConfig)
    split: SplitConfig = Field(default_factory=SplitConfig)
    xgboost: XGBoostConfig = Field(default_factory=XGBoostConfig)
    resnet: ResNetConfig = Field(default_factory=ResNetConfig)
    aggregation: AggregationConfig = Field(default_factory=AggregationConfig)

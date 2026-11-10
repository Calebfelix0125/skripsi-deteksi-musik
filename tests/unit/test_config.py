import pytest
from ml.config.schema import FeatureConfig, PreprocessConfig


def test_window_must_equal_segments_times_length():
    """Jumlah segmen WAJIB konstan; kalau tidak, shortcut durasi muncul lagi
    di tahap agregasi track-level."""
    PreprocessConfig(window_sec=20.0, segment_sec=5.0, n_segments=4)
    with pytest.raises(ValueError, match="n_segments"):
        PreprocessConfig(window_sec=25.0, segment_sec=5.0, n_segments=4)


def test_lowpass_cannot_exceed_nyquist():
    with pytest.raises(ValueError, match="Nyquist"):
        PreprocessConfig(sample_rate=32000, lowpass_hz=20000)


def test_dimensi_fitur_default_31():
    """12 dMFCC x (mean,std) + 4 spektral x IQR + irregularity x (mean,std) + LAT."""
    f = FeatureConfig()
    assert f.n_dmfcc == 12
    assert f.n_frame_features == 17
    assert f.n_features == 31


def test_config_lama_ditolak():
    """Artifact/config set fitur lama tidak boleh dimuat diam-diam."""
    with pytest.raises(ValueError):
        FeatureConfig(use_mfcc=True)


def test_ambang_lat_divalidasi():
    with pytest.raises(ValueError, match="lat_start"):
        FeatureConfig(lat_start_threshold=0.9, lat_stop_threshold=0.2)


# --- regresi: `extends` WAJIB benar-benar mewarisi --------------------------
# Sebelum perbaikan, kunci `extends` diabaikan diam-diam sehingga
# configs/run_*.yaml dimuat dengan seluruh nilai DEFAULT schema. `lowpass_hz`
# tidak punya default, jadi ia menjadi None di artifact -> model dilatih pada
# audio yang dipotong 3.054 Hz tapi diberi audio pita penuh saat inference.
# Terbukti mengubah satu lagu dari skor 0,877 (MANUSIA) jadi 0,984 (AI).

def test_extends_mewarisi_nilai_induk(tmp_path):
    from ml.config.loader import load_experiment

    (tmp_path / "induk.yaml").write_text(
        "name: induk\npreprocess:\n  lowpass_hz: 3054\n  n_mels_dummy: 0\n"
        .replace("  n_mels_dummy: 0\n", ""), encoding="utf-8")
    (tmp_path / "anak.yaml").write_text(
        "extends: induk.yaml\nname: anak\nxgboost:\n  max_depth: 9\n",
        encoding="utf-8")

    c = load_experiment(tmp_path / "anak.yaml")
    assert c.preprocess.lowpass_hz == 3054, "nilai induk hilang -- extends tidak bekerja"
    assert c.xgboost.max_depth == 9, "penimpaan anak tidak berlaku"


def test_extends_menggabung_ke_dalam_bukan_menimpa_blok(tmp_path):
    """Menimpa satu kunci di dalam `preprocess` tidak boleh membuang kunci lain
    di blok yang sama."""
    from ml.config.loader import load_experiment

    (tmp_path / "induk.yaml").write_text(
        "name: induk\npreprocess:\n  lowpass_hz: 3054\n  silence_trim_top_db: 40.0\n",
        encoding="utf-8")
    (tmp_path / "anak.yaml").write_text(
        "extends: induk.yaml\nname: anak\npreprocess:\n  silence_trim_top_db: 60.0\n",
        encoding="utf-8")

    c = load_experiment(tmp_path / "anak.yaml")
    assert c.preprocess.silence_trim_top_db == 60.0
    assert c.preprocess.lowpass_hz == 3054, "kunci lain di blok yang sama ikut terbuang"


def test_seluruh_config_run_mewarisi_lowpass():
    """Menguji berkas config SUNGGUHAN di configs/, bukan berkas buatan."""
    from pathlib import Path

    from ml.config.loader import load_experiment

    induk = load_experiment("configs/experiment.yaml")
    for f in sorted(Path("configs").glob("run_*.yaml")):
        c = load_experiment(f)
        assert c.preprocess.lowpass_hz == induk.preprocess.lowpass_hz, (
            f"{f.name}: lowpass_hz={c.preprocess.lowpass_hz}, "
            f"seharusnya {induk.preprocess.lowpass_hz} dari experiment.yaml")
        assert c.features.n_features == induk.features.n_features, f"{f.name}: n_features beda"


def test_extends_ke_berkas_tak_ada_gagal_keras(tmp_path):
    import pytest as _pt

    from ml.config.loader import load_experiment

    (tmp_path / "a.yaml").write_text("extends: tidak_ada.yaml\nname: a\n", encoding="utf-8")
    with _pt.raises(FileNotFoundError):
        load_experiment(tmp_path / "a.yaml")

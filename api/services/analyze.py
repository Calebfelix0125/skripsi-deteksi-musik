"""Orkestrasi: validasi upload -> predictor -> simpan -> response. Tanpa logika ML."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from psycopg.rows import dict_row

from api.config import AUDIO_STORAGE_DIR
from api.db.pool import db
from api.schemas.analyze import (AnalyzeInput, AnalyzeMeta, AnalyzeResponse,
                                 ModelResult)
from api.security.upload import (cleanup, hapus_permanen, save_temp,
                                 simpan_permanen, validate_extension,
                                 verify_audio)
from ml.inference.predictor import Predictor

_PREDICTOR: Predictor | None = None


def init_predictor(xgb_dir: str, resnet_dir: str | None = None,
                   device: str = "cpu") -> Predictor:
    global _PREDICTOR
    # resnet_dir boleh None -> hanya cabang XGBoost yang dimuat
    _PREDICTOR = Predictor(xgb_dir, resnet_dir, device)  # fail loud saat startup
    return _PREDICTOR


def get_predictor() -> Predictor:
    if _PREDICTOR is None:
        raise RuntimeError("Predictor belum di-init. Panggil init_predictor() saat startup.")
    return _PREDICTOR


def _config_hash(pred: Predictor) -> str:
    payload = json.dumps(pred.pcfg.model_dump(mode="json"), sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _simpan_ke_db(analysis_id: str, user_id: int, filename: str,
                  storage_key: str, ukuran: int, durasi: float, fmt: str,
                  models: dict) -> None:
    """Satu transaksi. Kalau salah satu INSERT gagal, keduanya batal --
    tidak akan ada analisis tanpa hasil, atau sebaliknya."""
    with db() as conn, conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO analyses (id, user_id, filename_original, storage_key,
                                  file_size_bytes, duration_sec, detected_format)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            """,
            (analysis_id, user_id, filename, storage_key, ukuran, durasi, fmt),
        )
        for nama, m in models.items():
            cur.execute(
                """
                INSERT INTO analysis_results
                    (analysis_id, model_name, model_version, threshold_used,
                     label, probability_ai, dispersion, confidence_band)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (analysis_id, nama, m["version"], m["threshold_used"],
                 m["label"], m["probability_ai"], m["dispersion"],
                 m["confidence_band"]),
            )


def analyze_upload(stream, filename: str, user_id: int,
                   model: str | None = None) -> AnalyzeResponse:
    """Urutan langkahnya disengaja, dan tidak boleh ditukar:

        1. simpan sementara + validasi
        2. inference
        3. pindahkan berkas ke penyimpanan permanen
        4. tulis ke database
        5. kalau langkah 4 gagal -> hapus lagi berkasnya

    Kalau database ditulis sebelum berkas dipindahkan, kegagalan pemindahan
    meninggalkan baris yang menunjuk berkas tak ada. Kalau berkas dipindahkan
    tanpa penghapusan di langkah 5, kegagalan INSERT meninggalkan berkas yatim
    yang tidak akan pernah terhapus karena tidak ada yang mencatatnya.
    """
    pred = get_predictor()
    # `model` None = semua model yang dimuat (perilaku lama). Ditolak SEBELUM
    # berkas disimpan supaya nama model yang salah tidak meninggalkan apa pun.
    if model is not None and model not in pred.model_names:
        raise ValueError(f"Model tidak dikenal: {model!r}. "
                         f"Pilihan yang tersedia: {pred.model_names}.")
    ext = validate_extension(filename)
    tmp = save_temp(stream, ext)
    dipindah = False
    storage_key = ""
    try:
        info = verify_audio(tmp)
        result = pred.predict(tmp, None if model is None else [model])

        storage_key, ukuran = simpan_permanen(tmp, AUDIO_STORAGE_DIR)
        dipindah = True

        # request_id dari predictor dipakai sebagai PRIMARY KEY analyses.
        import uuid
        analysis_id = uuid.uuid4().hex

        try:
            _simpan_ke_db(analysis_id, user_id, Path(filename).name, storage_key,
                          ukuran, round(info["duration_sec"], 2),
                          ext.lstrip("."), result["models"])
        except Exception:
            hapus_permanen(storage_key, AUDIO_STORAGE_DIR)   # jangan tinggalkan yatim
            raise

        return AnalyzeResponse(
            request_id=analysis_id,
            input=AnalyzeInput(
                filename_original=Path(filename).name,   # di-echo, TIDAK dipakai sbg path
                duration_sec=round(info["duration_sec"], 2),
                detected_format=ext.lstrip("."),
                n_segments_analyzed=result["n_segments_analyzed"],
            ),
            models={k: ModelResult(**v) for k, v in result["models"].items()},
            meta=AnalyzeMeta(
                preprocess_config_hash=_config_hash(pred),
                aggregation_method=result["aggregation_method"],
                total_time_ms=result["total_time_ms"],
            ),
        )
    finally:
        if not dipindah:
            cleanup(tmp)      # gagal sebelum dipindah -> bersihkan berkas sementara

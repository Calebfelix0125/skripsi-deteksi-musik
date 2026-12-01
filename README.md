# AIGM Detection — XGBoost vs ResNet-18 (SONICS vs FMA large)

Kode penelitian skripsi *"Perbandingan Machine Learning dan Deep Learning untuk
Mendeteksi AI-Generated Music"*.

- **Kelas AI**: seluruh lagu SONICS (Suno & Udio) — 49.074 kandidat
- **Kelas orisinil**: seluruh FMA large (potongan 30 s) — 106.574 kandidat
- Tanpa filter vokal/genre/durasi metadata; satu-satunya syarat adalah syarat
  teknis: audio bisa didekode dan masih ≥ 20 s setelah trim hening.
- **Kelas seimbang**: N = min(OK_ai, OK_real) → 49.073 lagu per kelas.
- **Split**: per lagu, stratifikasi kelas, skenario 70:30 / 80:20 / 90:10.
- **Metrik uji**: precision, recall, F1-score per kelas + accuracy keseluruhan (+ confusion matrix).

## Struktur

```
scripts/   pipeline (lihat urutan di bawah)
ml/        library: config, preprocessing, fitur, model, training, inference, evaluasi
api/ web/  aplikasi web (FastAPI + Streamlit), membaca model dari models/
configs/   experiment.yaml + run_xgboost_cw_off.yaml + run_resnet_<optimizer>.yaml (adam, rmsprop, sgd, adagrad)
datasets/sonics/   kandidat, log preprocessing, fitur, log-mel, split per skenario
models/sonics/<skenario>/   artifact model
experiments/sonics/<skenario>/   hasil evaluasi uji
db/        skema database aplikasi web
tests/     unit test
```

## Instalasi

```powershell
python -m pip install -r requirements/train.txt   # pipeline + training
python -m pip install -r requirements/infer.txt -r requirements/web.txt   # aplikasi web (lihat db/README.md)
# butuh ffmpeg di PATH
```

## Urutan menjalankan (PowerShell, dari folder proyek)

```powershell
# 1. Daftar kandidat (SONICS + FMA large)
python scripts/07k_kandidat_semua.py --sonics-dir "C:\Users\Caleb Lixnath\Downloads\archive (1)"

# 2. Preprocessing per lagu -> fitur XGBoost + log-mel ResNet (resumable, Ctrl+C aman)
python scripts/06d_proses_fitur_mel.py --workers 4

# 3. Pilih seimbang + split 70:30/80:20/90:10 + features.npz per skenario
python scripts/07l_split_fitur_semua.py

# 4. Latih + evaluasi uji ketiga skenario
python scripts/16_jalankan_skenario_sonics.py                                   # XGBoost
python scripts/16_jalankan_skenario_sonics.py --model resnet --device cpu --num-workers 2
#    --optimizer adam sgd : hanya optimizer tertentu (default: adam rmsprop sgd adagrad)
#    --hanya-evaluasi : hitung ulang evaluasi tanpa melatih
#    --latih-ulang    : latih ulang walaupun model sudah ada
#    --skenario 80_20 : satu skenario saja

# 5. (opsional) Generalisasi lintas generator: latih hanya Suno / hanya Udio
python scripts/18_lintas_generator.py                                           # XGBoost, 80:20
```

| Langkah | Script | Keterangan |
|---|---|---|
| Kandidat | `07k_kandidat_semua.py` | SONICS `fake_songs` + seluruh `fma_large.zip` (folder lama dipakai bila ada) |
| Preprocessing | `06d_proses_fitur_mel.py` | decode 32 kHz → trim hening → lowpass 3.054 Hz → −23 LUFS → MP3 128 kbps → 4 segmen × 5 s → fitur 31 dimensi + log-mel float16. Audio terproses tidak disimpan (hemat disk). |
| Split | `07l_split_fitur_semua.py` | acak per lagu, stratifikasi kelas; fold 0 dari bagian latih = validasi |
| XGBoost | `09_train_xgboost.py` | 5-fold CV di data latih; per fold early stopping + threshold di validasi; model disimpan = fold dengan AUC-ROC validasi tertinggi, ringkasan per fold di `val_*_cv.csv` |
| ResNet-18 | `10_train_resnet.py` | membaca log-mel; 5-fold CV (fold sama dengan XGBoost), 3 epoch per fold, LR konstan (tanpa scheduler); satu run = satu optimizer (Adam, RMSprop, SGD, Adagrad; LR default PyTorch); normalisasi dari data latih tiap fold; model disimpan = fold dengan AUC-ROC validasi tertinggi; ringkasan per fold di `val_resnet_<optimizer>_cv.csv`, kurva per epoch di `..._history.csv`; checkpoint per epoch + fold selesai disimpan (bisa dilanjutkan) |
| Evaluasi | `12_evaluate_test.py`, `15_evaluasi_per_kelas.py` | data uji: precision, recall, F1 per kelas + accuracy keseluruhan |
| Semua skenario | `16_jalankan_skenario_sonics.py` | 09/10 → 12 → 15 untuk tiap skenario (ResNet: tiap optimizer) + `experiments/sonics/ringkasan_skenario.csv` + `ringkasan_cv_resnet.csv` |
| Lintas generator | `18_lintas_generator.py` | XGBoost dilatih hanya dengan Suno atau hanya dengan Udio (manusia diseimbangkan per fold, fold sama dengan 07l), diuji di data uji skenario yang utuh → recall in-domain vs generator yang belum pernah dilihat; `experiments/sonics/<skenario>/lintas_generator/ringkasan.csv` + `ringkasan_per_versi.csv` |

Class weighting tidak dipakai karena data seimbang. Nama `cw_off` pada config
dan folder model dipertahankan supaya model yang sudah dilatih tetap cocok.

## Aplikasi web

```powershell
python -m uvicorn api.main:app --reload --port 8000     # terminal 1
python -m streamlit run web/app.py                      # terminal 2
```

`.env`: `XGB_ARTIFACT=models/sonics/80_20/xgboost_cw_off`; isi
`RESNET_ARTIFACT=models/sonics/80_20/resnet_<optimizer>` (mis. `resnet_adam`) setelah ResNet dilatih.
Cek model yang dimuat: `http://localhost:8000/api/v1/models`.

### Verifikasi ahli (email)

Di akhir disclaimer pada kartu hasil (halaman utama dan Riwayat) ada tautan
"Klik disini untuk verifikasi audio ini dengan ahli." Setelah dikonfirmasi,
server mengirim audio analisis itu sebagai lampiran email ke `EMAIL_AHLI`.

- Pengirimnya satu kotak surat milik aplikasi (`SMTP_USER`), bukan alamat
  pengguna. Nama pengirim memuat nama pengguna dan `Reply-To` berisi email
  pengguna, jadi balasan ahli langsung sampai ke pengguna.
- `.env`: isi `SMTP_PASSWORD` dengan App Password Google milik `SMTP_USER`
  (butuh Verifikasi 2 Langkah; buat di `myaccount.google.com/apppasswords`).
  Selama kosong, fitur ini membalas "belum dikonfigurasi" dan sisanya tetap jalan.
- Kode: `api/services/verifikasi.py`, endpoint `POST /api/v1/history/{id}/verify`.

## Prinsip yang dijaga

| Aturan | Ditegakkan oleh |
|---|---|
| Preprocessing training & inference memakai fungsi yang sama | `ml/preprocessing/audio.py::load_and_normalize` |
| Konfigurasi inference dibaca dari artifact, bukan dari YAML | `ml/inference/predictor.py` |
| `ml/inference` tidak meng-import `ml/training`; `ml/` tidak meng-import `api/` | `tests/unit/test_imports.py` |
| Parameter yang dipelajari dari data (normalisasi mel, threshold) hanya dari latih/validasi | `10_train_resnet.py`, `09_train_xgboost.py` |
| Jumlah segmen per lagu konstan (4) | `ml/data/segmenter.py` |

## Catatan metodologi (perlu disebut di skripsi)

1. **Vokal tidak seimbang antar-kelas.** Semua lagu SONICS ber-vokal, FMA
   bercampur. Pada XGBoost 80:20, lagu FMA ber-vokal lebih sering salah
   ditebak AI (akurasi ±0,66) dibanding yang instrumental (±0,89). Kolom
   `vokal_metadata` (Echonest, hanya ±12% lagu FMA) disimpan di manifest.
2. **Sumber dataset berbeda per kelas** (SONICS vs FMA indie/amatir): lagu
   komersial bervokal (mis. Taylor Swift) cenderung terdeteksi AI.
3. **Genre tidak dicocokkan**; taksonomi FMA dan SONICS berbeda.
4. **Split tanpa grup**: artis FMA dan pasangan generasi SONICS
   (`_suno_0`/`_suno_1`) bisa terpisah ke latih dan uji → estimasi optimistis.
5. **Lowpass 3.054 Hz** dipertahankan dari audit korpus proyek awal.
6. **Duplikat** hanya dicek berdasarkan ID lagu, belum berdasarkan isi audio.

## Testing

```powershell
python -m pytest -q tests
```

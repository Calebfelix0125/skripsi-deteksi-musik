-- =====================================================================
-- aigm_web -- skema database SITUS WEB
-- =====================================================================
-- Database ini HANYA untuk aplikasi web: autentikasi + riwayat analisis.
-- Ia TIDAK menyimpan apa pun yang dipakai training, preprocessing, atau
-- feature extraction. Semua itu tetap tinggal di datasets/ dan models/,
-- dan tidak boleh dicampur ke sini.
--
-- Cara menjalankan di pgAdmin 4:
--   1. Klik kanan Databases -> Create -> Database... -> nama: aigm_web
--   2. Klik database aigm_web -> Tools -> Query Tool
--   3. Buka berkas ini (ikon folder) lalu jalankan (F5)
--
-- Skrip ini AMAN dijalankan berulang: setiap objek dibuat dengan
-- IF NOT EXISTS, jadi menjalankannya dua kali tidak merusak apa pun.
-- =====================================================================


-- ---------------------------------------------------------------------
-- users -- akun untuk register/login
-- ---------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS users (
    id             BIGSERIAL     PRIMARY KEY,

    -- Disimpan sudah huruf kecil. CHECK-nya bukan hiasan: tanpa itu
    -- "Budi@x.com" dan "budi@x.com" lolos UNIQUE sebagai dua akun berbeda,
    -- lalu user bingung kenapa passwordnya "salah".
    email          VARCHAR(255)  NOT NULL UNIQUE
                                 CHECK (email = lower(email)),

    -- Hash bcrypt/argon2. Password mentah TIDAK PERNAH masuk kolom ini.
    password_hash  VARCHAR(255)  NOT NULL,

    -- Opsional saat register; hanya dipakai kalau UI menampilkan nama.
    display_name   VARCHAR(100),

    created_at     TIMESTAMPTZ   NOT NULL DEFAULT now()
);


-- ---------------------------------------------------------------------
-- sessions -- membuat login bertahan saat halaman di-refresh
-- ---------------------------------------------------------------------
-- Streamlit tidak dapat menulis cookie secara bawaan dan st.session_state
-- hilang saat refresh, jadi status login harus dititipkan ke browser lewat
-- cookie dan diverifikasi ke tabel ini setiap halaman dimuat.
CREATE TABLE IF NOT EXISTS sessions (
    -- SHA-256 (heksadesimal, 64 karakter) DARI token, bukan tokennya.
    -- Prinsipnya sama dengan password: kalau isi database bocor, token di
    -- dalamnya tidak dapat dipakai untuk masuk.
    id          CHAR(64)     PRIMARY KEY,

    user_id     BIGINT       NOT NULL
                             REFERENCES users(id) ON DELETE CASCADE,

    expires_at  TIMESTAMPTZ  NOT NULL,
    created_at  TIMESTAMPTZ  NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_sessions_user    ON sessions (user_id);
CREATE INDEX IF NOT EXISTS idx_sessions_expires ON sessions (expires_at);


-- ---------------------------------------------------------------------
-- analyses -- satu baris = satu unggahan yang BERHASIL dianalisis
-- ---------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS analyses (
    -- Memakai request_id yang sudah dibuat API (uuid4().hex, 32 karakter,
    -- lihat api/services/analyze.py). Tidak dapat ditebak, jadi URL
    -- /history/{id} tidak bisa dienumerasi orang lain.
    id                 CHAR(32)      PRIMARY KEY,

    user_id            BIGINT        NOT NULL
                                     REFERENCES users(id) ON DELETE CASCADE,

    -- Nama asli dari user, hanya untuk ditampilkan. TIDAK PERNAH dipakai
    -- sebagai path -- itu yang mencegah path traversal.
    filename_original  VARCHAR(255)  NOT NULL,

    -- Nama berkas UUID di penyimpanan server. UNIQUE supaya dua baris
    -- tidak pernah menunjuk berkas fisik yang sama.
    storage_key        VARCHAR(255)  NOT NULL UNIQUE,

    file_size_bytes    INTEGER       NOT NULL CHECK (file_size_bytes > 0),

    -- Diukur ffprobe. api/security/upload.py membatasi 20-600 detik.
    duration_sec       NUMERIC(6,2)  NOT NULL CHECK (duration_sec > 0),

    -- Daftarnya mengikuti ALLOWED_EXT di api/security/upload.py.
    detected_format    VARCHAR(8)    NOT NULL
                                     CHECK (detected_format IN
                                            ('mp3', 'wav', 'flac', 'm4a')),

    created_at         TIMESTAMPTZ   NOT NULL DEFAULT now()
);

-- Satu-satunya query panas: "riwayat saya, terbaru dulu".
CREATE INDEX IF NOT EXISTS idx_analyses_user_created
    ON analyses (user_id, created_at DESC);


-- ---------------------------------------------------------------------
-- analysis_results -- satu baris = satu MODEL pada satu analisis
-- ---------------------------------------------------------------------
-- Dipisah dari analyses karena Predictor mengembalikan hasil per model
-- (lihat ml/inference/predictor.py). Menaruhnya sebagai kolom
-- xgb_label / resnet_label akan pecah begitu jumlah model berubah.
CREATE TABLE IF NOT EXISTS analysis_results (
    id               BIGSERIAL     PRIMARY KEY,

    analysis_id      CHAR(32)      NOT NULL
                                   REFERENCES analyses(id) ON DELETE CASCADE,

    model_name       VARCHAR(20)   NOT NULL,     -- 'xgboost' | 'resnet18'

    -- Dari lineage.json milik artifact. Membedakan hasil yang dibuat
    -- sebelum dan sesudah model dilatih ulang.
    model_version    VARCHAR(50)   NOT NULL,

    -- Ambang yang BERLAKU SAAT ITU. Wajib disimpan: label dihitung
    -- probability_ai >= threshold, dan nilainya berbeda antar model
    -- (cw_off 0,900 vs cw_on 0,420). Tanpa kolom ini, riwayat lama
    -- tampak seperti bug setelah model diganti.
    threshold_used   NUMERIC(4,3)  NOT NULL
                                   CHECK (threshold_used > 0
                                      AND threshold_used < 1),

    label            VARCHAR(4)    NOT NULL
                                   CHECK (label IN ('ai', 'real')),

    probability_ai   NUMERIC(6,5)  NOT NULL
                                   CHECK (probability_ai BETWEEN 0 AND 1),

    -- Simpangan antar segmen. confidence_band diturunkan dari sini.
    dispersion       NUMERIC(6,5)  NOT NULL CHECK (dispersion >= 0),

    -- Sengaja disimpan hasilnya, bukan dihitung ulang saat menampilkan:
    -- ambang 0,10/0,25 di ml/inference/predictor.py ditandai [ENG] dan
    -- bisa dikalibrasi ulang. Menyimpannya menjaga riwayat tetap sama
    -- dengan yang dulu dilihat user.
    confidence_band  VARCHAR(6)    NOT NULL
                                   CHECK (confidence_band IN
                                          ('low', 'medium', 'high')),

    -- Satu model hanya boleh punya satu hasil per analisis.
    CONSTRAINT uq_analysis_model UNIQUE (analysis_id, model_name)
);

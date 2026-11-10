# Database situs web — `aigm_web`

Database ini **hanya** untuk aplikasi web: autentikasi dan riwayat analisis.
Ia tidak menyimpan apa pun yang dipakai training, preprocessing, atau feature
extraction — semua itu tetap di `datasets/` dan `models/`.

Empat tabel, 26 kolom. Tidak ada tabel role/permission, tidak ada tabel model,
tidak ada penyimpanan fitur.

---

## LANGKAH 1 — Buat database di pgAdmin 4

1. Buka pgAdmin 4, sambungkan ke server PostgreSQL Anda
2. Klik kanan **Databases** → **Create** → **Database…**
3. Isi **Database**: `aigm_web`
4. Tab **Definition** → **Encoding**: `UTF8`
5. **Save**

> Encoding UTF8 penting: nama berkas lagu sering memuat karakter non-ASCII
> (aksen, Cyrillic, CJK). `filename_original` menyimpannya apa adanya.

## LANGKAH 2 — Jalankan skrip skema

1. Klik database **aigm_web** sekali (pastikan ia yang terpilih, bukan `postgres`)
2. Menu **Tools** → **Query Tool**
3. Ikon folder (**Open File**) → pilih `db/001_initial_schema.sql`
4. Jalankan dengan **F5** atau tombol ▶

Yang harus muncul di panel Messages:

```
CREATE TABLE
CREATE TABLE
CREATE INDEX
CREATE INDEX
CREATE TABLE
CREATE INDEX
CREATE TABLE

Query returned successfully in ... msec.
```

Skrip ini aman dijalankan berulang — semua objek memakai `IF NOT EXISTS`.

## LANGKAH 3 — Verifikasi

Jalankan di Query Tool:

```sql
SELECT table_name,
       (SELECT count(*) FROM information_schema.columns c
         WHERE c.table_name = t.table_name) AS jumlah_kolom
FROM information_schema.tables t
WHERE table_schema = 'public'
ORDER BY table_name;
```

Hasil yang benar:

| table_name | jumlah_kolom |
|---|---:|
| `analyses` | 8 |
| `analysis_results` | 9 |
| `sessions` | 4 |
| `users` | 5 |

Periksa juga foreign key-nya benar-benar terpasang:

```sql
SELECT tc.table_name, kcu.column_name,
       ccu.table_name AS menunjuk_ke, rc.delete_rule
FROM information_schema.table_constraints tc
JOIN information_schema.key_column_usage kcu
     ON tc.constraint_name = kcu.constraint_name
JOIN information_schema.constraint_column_usage ccu
     ON tc.constraint_name = ccu.constraint_name
JOIN information_schema.referential_constraints rc
     ON tc.constraint_name = rc.constraint_name
WHERE tc.constraint_type = 'FOREIGN KEY'
ORDER BY tc.table_name;
```

Ketiga barisnya harus ber-`delete_rule = CASCADE`:

```
analyses          user_id      -> users      CASCADE
analysis_results  analysis_id  -> analyses   CASCADE
sessions          user_id      -> users      CASCADE
```

## LANGKAH 4 — Uji CASCADE benar-benar bekerja

Ini menguji perilaku, bukan sekadar melihat definisinya. Jalankan sekaligus:

```sql
BEGIN;

INSERT INTO users (email, password_hash)
VALUES ('uji@contoh.com', 'hash_palsu');

INSERT INTO analyses (id, user_id, filename_original, storage_key,
                      file_size_bytes, duration_sec, detected_format)
SELECT 'a'||repeat('0',31), id, 'lagu uji.mp3', 'uji.mp3', 123456, 200.5, 'mp3'
FROM users WHERE email = 'uji@contoh.com';

INSERT INTO analysis_results (analysis_id, model_name, model_version,
                              threshold_used, label, probability_ai,
                              dispersion, confidence_band)
VALUES ('a'||repeat('0',31), 'xgboost', 'cw_off', 0.900, 'ai', 0.87, 0.05, 'high');

SELECT 'sebelum hapus' AS tahap,
       (SELECT count(*) FROM analyses)         AS analyses,
       (SELECT count(*) FROM analysis_results) AS results;

DELETE FROM users WHERE email = 'uji@contoh.com';

SELECT 'sesudah hapus' AS tahap,
       (SELECT count(*) FROM analyses)         AS analyses,
       (SELECT count(*) FROM analysis_results) AS results;

ROLLBACK;
```

Harus terlihat `1, 1` lalu `0, 0`. Menghapus satu user ikut menghapus analisis
dan hasilnya. `ROLLBACK` di akhir membuang seluruh data uji, jadi database
kembali kosong.

## LANGKAH 5 — Uji CHECK constraint menolak data buruk

Setiap perintah di bawah **harus GAGAL**. Kalau ada yang berhasil,
constraint-nya tidak terpasang.

```sql
-- email huruf besar harus ditolak
INSERT INTO users (email, password_hash) VALUES ('Budi@X.com', 'h');

-- label di luar ai/real harus ditolak
INSERT INTO analysis_results (analysis_id, model_name, model_version,
    threshold_used, label, probability_ai, dispersion, confidence_band)
VALUES ('x', 'xgboost', 'v1', 0.9, 'mungkin', 0.5, 0.1, 'high');

-- probabilitas di luar 0..1 harus ditolak
INSERT INTO analysis_results (analysis_id, model_name, model_version,
    threshold_used, label, probability_ai, dispersion, confidence_band)
VALUES ('x', 'xgboost', 'v1', 0.9, 'ai', 1.7, 0.1, 'high');

-- format tak dikenal harus ditolak
INSERT INTO analyses (id, user_id, filename_original, storage_key,
    file_size_bytes, duration_sec, detected_format)
VALUES ('y', 1, 'a.ogg', 'a.ogg', 100, 30, 'ogg');
```

---

## Membersihkan sesi kedaluwarsa

Tidak ada penghapusan otomatis. Jalankan sesekali, atau panggil dari aplikasi
saat login:

```sql
DELETE FROM sessions WHERE expires_at < now();
```

## Catatan

- **Berkas audio tidak disimpan di database.** Yang tersimpan hanya
  `storage_key`, yaitu nama berkas di direktori penyimpanan server.
  Menghapus baris `analyses` **tidak** menghapus berkas fisiknya — itu harus
  dilakukan kode aplikasi.
- `sessions.id` berisi **SHA-256 dari token**, bukan tokennya. Kalau isi
  database bocor, token di dalamnya tidak dapat dipakai masuk.
- `analyses.id` memakai `request_id` yang sudah dibuat API
  (`uuid4().hex`, 32 karakter), bukan angka berurutan — supaya URL
  `/history/{id}` tidak bisa dienumerasi.

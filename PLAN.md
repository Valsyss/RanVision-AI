# Rencana Pelaksanaan Proyek (PLAN.md)
## Sistem Klasifikasi Jenis Sampah Menggunakan Metode Deep Learning Berbasis Computer Vision (RanVision AI)

**Versi Dokumen:** 1.1.0 (diperbarui: antarmuka dialihkan dari Streamlit ke Flask; status disesuaikan dengan kemajuan aktual)  
**Metode Eksekusi:** Iteratif Berbasis Fase (6 Fase Terstruktur)  
**Estimasi Total Durasi:** 6 Minggu (Fleksibel untuk Proyek Semester KCB atau Sprint Intensif 2–3 Minggu)

---

## 1. Gambaran Umum Lini Masa (Roadmap)

```mermaid
flowchart LR
    P1[Fase 1: Inisiasi & Setup Lingkungan] --> P2[Fase 2: Akuisisi Dataset Kaggle & EDA]
    P2 --> P3[Fase 3: Baseline CNN & MobileNetV2 Training]
    P3 --> P4[Fase 4: Evaluasi, Tuning & Grad-CAM]
    P4 --> P5[Fase 5: Pengembangan Web App Flask]
    P5 --> P6[Fase 6: Pengujian End-to-End, Deployment & Laporan KCB]
```

---

## 2. Work Breakdown Structure (WBS) Detail

### Fase 1: Inisiasi Proyek & Persiapan Lingkungan (Minggu 1)
**Tujuan:** Menyiapkan fondasi repositori, environment Python lokal, akun Kaggle API, dan integrasi Google Colab + Google Drive.

| Kode | Tugas Utama | Deskripsi Aktivitas | Output / Artefak | Status |
| :--- | :--- | :--- | :--- | :---: |
| **1.1** | Finalisasi Scope & PRD | Menetapkan judul, jumlah kelas sampah (6 kelas utama / opsi 12 kelas), KPI akurasi & latensi. | `PRD.md`, `README.md` | Selesai |
| **1.2** | Desain Arsitektur Sistem | Merancang pipeline OpenCV, arsitektur CNN vs MobileNetV2, dan desain antarmuka web (semula Streamlit, kini Flask). | `DESIGN.md` | Selesai |
| **1.3** | Setup Repositori & Env Lokal | Membuat virtual environment Python, menginstal `requirements.txt`, konfigurasi `.gitignore`. | `.venv`, `requirements.txt`, `.gitignore` | Selesai |
| **1.4** | Setup Kaggle API & Google Colab | Menghasilkan token `kaggle.json`, mengonfigurasi folder proyek di Google Drive untuk penyimpanan dataset & model checkpoint Colab. | Koneksi Colab ↔ Kaggle ↔ Drive teruji | Selesai |

**Kriteria Selesai Fase 1:** Notebook uji di Google Colab dapat mendeteksi GPU (mis. Tesla T4) dan mengunduh dataset sampel via perintah `kaggle` CLI tanpa error.

---

### Fase 2: Akuisisi Dataset Kaggle, EDA & Pipeline Preprocessing (Minggu 2)
**Tujuan:** Mengunduh, mengaudit kualitas data citra sampah, mencegah kebocoran data (*data leakage*), dan menyiapkan split data siap latih.

| Kode | Tugas Utama | Deskripsi Aktivitas | Output / Artefak |
| :--- | :--- | :--- | :--- |
| **2.1** | Download & Inspeksi Struktur Dataset | Mengunduh dataset Garbage Classification dari Kaggle, memverifikasi struktur folder per kelas. | Dataset mentah di `data/raw/` |
| **2.2** | Pembersihan Data (Data Cleaning) | Memeriksa file gambar korup (0 byte / gagal baca OpenCV), format warna aneh (CMYK/RGBA), dan mendeteksi duplikat identik (perceptual/MD5 hash) agar tidak bocor ke Test Set. | Script/Notebook `01_eda_and_data_prep.ipynb`, laporan data bersih |
| **2.3** | Exploratory Data Analysis (EDA) | Menghitung distribusi jumlah gambar per kelas, distribusi resolusi/rasio aspek, kecerahan rata-rata, dan visualisasi sampel acak tiap kelas. | Grafik distribusi kelas & resolusi |
| **2.4** | Stratified Splitting (70/15/15) | Membagi data menjadi `train` (70%), `val` (15%), dan `test` (15%) dengan `random_state=42` dan verifikasi nol overlap antar split. | Folder/manifest `train`, `val`, `test` |
| **2.5** | Implementasi `src/preprocessing.py` | Membuat modul fungsi terstandar: konversi BGR→RGB, EXIF transpose, resizing `224x224`, CLAHE opsional, dan fungsi normalisasi spesifik model. | `src/preprocessing.py` teruji |

**Kriteria Selesai Fase 2:** Dataset bersih 100%, tidak ada file korup/duplikat lintas split, dan grafik distribusi kelas terdokumentasi untuk laporan KCB.

---

### Fase 3: Pemodelan Deep Learning di Google Colab (Minggu 3)
**Tujuan:** Membangun dan melatih dua pendekatan model (Baseline Custom CNN dan Transfer Learning MobileNetV2) di Google Colab GPU.

| Kode | Tugas Utama | Deskripsi Aktivitas | Output / Artefak |
| :--- | :--- | :--- | :--- |
| **3.1** | Pembangunan `tf.data` / Generator Pipeline | Menyusun data loader efisien (`cache()`, `prefetch(AUTOTUNE)`) dan pipeline augmentasi citra khusus untuk `train`. | Pipeline data cepat tanpa bottleneck I/O |
| **3.2** | Pelatihan Baseline Custom CNN | Membangun 4-block CNN + `GlobalAveragePooling2D`, melatih 25–35 epoch dengan `EarlyStopping` dan `ModelCheckpoint`. | `notebooks/02_baseline_cnn_training.ipynb`, `models/baseline_cnn_best.keras` |
| **3.3** | MobileNetV2 Stage 1 (Feature Extraction) | Memuat MobileNetV2 `weights='imagenet', include_top=False` (frozen), melatih custom classification head selama 10–15 epoch (`lr=1e-3`). | Checkpoint Stage 1 |
| **3.4** | MobileNetV2 Stage 2 (Fine-Tuning) | Membuka 30–50 layer atas MobileNetV2 (BatchNorm tetap frozen), melatih dengan `lr=1e-5`, `class_weight` (jika imbalance), dan `ReduceLROnPlateau`. | `notebooks/03_mobilenetv2_finetuning_eval.ipynb`, `models/mobilenetv2_waste_best.keras` |
| **3.5** | Ekspor Artefak & Metadata | Menyimpan `mobilenetv2_waste_best.keras`, versi ringan `.tflite` (opsional), dan `class_indices.json`. | Artefak lengkap di `models/` |

**Kriteria Selesai Fase 3:** Kedua model terlatih hingga konvergen tanpa *overfitting* parah (selisih `train_acc` vs `val_acc` terjaga < 8%) dan tersimpan aman di Google Drive & folder `models/` lokal.

---

### Fase 4: Evaluasi Ilmiah, Error Analysis & Explainable AI (Minggu 4)
**Tujuan:** Mengevaluasi model pada Test Set terpisah, membandingkan performa secara adil, melakukan analisis kesalahan, dan membangun Grad-CAM.

| Kode | Tugas Utama | Deskripsi Aktivitas | Output / Artefak |
| :--- | :--- | :--- | :--- |
| **4.1** | Evaluasi Kuantitatif Test Set | Menghitung *Accuracy, Macro Precision, Macro Recall, Macro F1-Score, Weighted F1-Score*, serta *Confusion Matrix* untuk CNN dan MobileNetV2. | `models/metrics_summary.json`, gambar confusion matrix |
| **4.2** | Benchmarking Ukuran & Latensi | Mengukur jumlah parameter, ukuran file (MB), dan rata-rata waktu inferensi per citra di CPU (`ms/image`). | Tabel perbandingan arsitektur |
| **4.3** | Error Analysis (Analisis Misklasifikasi) | Menginspeksi 15–20 gambar yang salah diprediksi di Test Set untuk memahami pola kebingungan model (misal `glass` vs `plastic` transparan, atau `paper` vs `cardboard`). | Catatan temuan error analysis |
| **4.4** | Implementasi & Uji Grad-CAM (`src/gradcam.py`) | Mengimplementasikan gradien dari layer `out_relu` MobileNetV2 dan memverifikasi heatmap overlay OpenCV fokus pada objek sampah. | `src/gradcam.py` + sampel visual Grad-CAM |
| **4.5** | Iterasi Tuning (Jika Target < 90%) | Jika akurasi < 90%, lakukan penyesuaian (misal dropout, jumlah layer unfreeze, augmentasi, atau pembersihan label ambigu). | Model terkalibrasi mencapai target KPI |

**Kriteria Selesai Fase 4:** Model MobileNetV2 melampaui Baseline CNN secara signifikan, seluruh metrik evaluasi & visualisasi Grad-CAM terdokumentasi di `metrics_summary.json` dan `models/eval_assets/`.

---

### Fase 5: Pengembangan Aplikasi Web Flask (Minggu 5)
**Tujuan:** Membangun website klasifikasi yang cepat, stabil, informatif, dan ramah pengguna (laptop dan HP). Antarmuka memakai HTML/CSS/JS dan server **Flask** (menggantikan rencana awal Streamlit).

| Kode | Tugas Utama | Deskripsi Aktivitas | Output / Artefak | Status |
| :--- | :--- | :--- | :--- | :---: |
| **5.1** | Server Flask & endpoint inferensi | Route `/` (halaman), `/predict` (unggah citra → JSON probabilitas 6 kelas), `/metrics` (metrik dari `metrics_summary.json`). Model dimuat sekali saat server mulai; urutan kelas dibaca dari `models/class_indices.json`; input float32 0–255 (normalisasi sudah di dalam model). | `app/app.py` | Selesai |
| **5.2** | Halaman Klasifikasi | Dropzone (khusus laptop), menu "Mulai Deteksi" (Ambil Gambar / Pilih dari Galeri), pratinjau pop-up dengan tombol **Ganti Gambar** dan **Analisis**, hasil otomatis tergulir ke bagian prediksi, distribusi probabilitas 6 kelas, dan rekomendasi pemilahan. | `app/templates/index.html`, `app/static/` | Selesai |
| **5.3** | Kamera | Ambil foto langsung lewat kamera perangkat (`getUserMedia`, dengan cadangan `<input capture>`). Wajib HTTPS atau localhost. | Fitur kamera di halaman Klasifikasi | Selesai |
| **5.4** | Halaman Performa Model & Panduan | Performa Model menampilkan metrik aktual MobileNetV2 (akurasi, F1, matriks konfusi 6×6, metrik per kelas, kurva training). Panduan Pemilahan masih 4 kategori. | Halaman 2 dan 3 | Sebagian (Panduan belum 6 kelas) |
| **5.5** | Fitur lanjutan | Modul `src/waste_advisor.py` dan `src/inference.py`, Grad-CAM di web, toggle CLAHE, ambang keyakinan 0.60, riwayat prediksi + ekspor CSV, uji paritas Colab vs web. | — | Belum |

**Kriteria Selesai Fase 5:** Website berjalan di lokal tanpa error, model termuat sekali per server, dan seluruh fitur pada `docs/FLASK_APP.md` berfungsi. Fitur lanjutan (5.5) bersifat opsional.

---

### Fase 6: Pengujian Menyeluruh, Deployment & Finalisasi Akademik (Minggu 6)
**Tujuan:** Memvalidasi ketahanan sistem pada kondisi dunia nyata, deployment ke cloud (opsional), dan penyusunan materi presentasi/laporan KCB.

| Kode | Tugas Utama | Deskripsi Aktivitas | Output / Artefak |
| :--- | :--- | :--- | :--- |
| **6.1** | Pengujian Dunia Nyata (Real-World Stress Test) | Mengambil foto sampah nyata menggunakan kamera HP di berbagai kondisi pencahayaan dan latar belakang, lalu mencatat akurasi & *confidence*. | Laporan hasil uji lapangan |
| **6.2** | Pengujian Edge Case & Error Handling | Menguji upload file korup, gambar bukan sampah (wajah/teks), gambar PNG transparan, dan penolakan izin kamera. | Seluruh skenario error tertangani mulus |
| **6.3** | Publikasi / Deployment | Demo publik sementara lewat **Cloudflare Tunnel** dari laptop (gratis, HTTPS). Hosting tetap membutuhkan RAM ≥ 1–2 GB untuk TensorFlow (VPS atau Cloud Run); lihat `docs/DEPLOYMENT.md`. | Link demo publik |
| **6.4** | Finalisasi Dokumentasi & Slide Presentasi KCB | Memperbarui `README.md` dengan hasil metrik final yang aktual, menyusun laporan akhir KCB dan demo video/skenario presentasi. | Dokumen final siap sidang/penilaian |

---

## 3. Matriks Peran & Tanggung Jawab (Jika Dikerjakan Tim)

Jika proyek dikerjakan dalam kelompok (2–4 mahasiswa), pembagian peran yang direkomendasikan adalah sebagai berikut:

| Peran | Fokus Utama | Tanggung Jawab Kunci |
| :--- | :--- | :--- |
| **Lead ML / Data Engineer** | Dataset & Preprocessing | Akuisisi dataset Kaggle, pembersihan data, EDA, *Stratified Split*, dan pemeliharaan `src/preprocessing.py`. |
| **Deep Learning Engineer** | Pemodelan & Evaluasi | Pelatihan Baseline CNN & MobileNetV2 di Colab, tuning hyperparameter, evaluasi Confusion Matrix, dan implementasi `src/gradcam.py`. |
| **CV & App Engineer** | Flask & Web UI | Pengembangan `app/app.py` dan antarmuka web, integrasi kamera, `src/waste_advisor.py`, dan deployment. |
| **QA & Technical Writer** | Pengujian & Dokumentasi KCB | Uji paritas Colab vs web, stress-test foto asli, penyusunan laporan akhir KCB, slide presentasi, dan validasi dokumentasi `.md`. |

*(Catatan: Jika dikerjakan secara individu, urutan fase 1 → 6 di atas dirancang agar tetap dapat diselesaikan secara bertahap dan terukur oleh satu orang.)*

---

## 4. Daftar Risiko Proyek & Rencana Mitigasi

| ID | Risiko | Dampak | Probabilitas | Strategi Mitigasi |
| :---: | :--- | :---: | :---: | :--- |
| **R-01** | Sesi GPU Google Colab terputus (*timeout*) di tengah training | Sedang | Tinggi | Simpan checkpoint dan dataset terproses langsung ke **Google Drive** setiap epoch melalui `ModelCheckpoint`. |
| **R-02** | Akurasi MobileNetV2 stagnan di bawah 85% | Tinggi | Sedang | Periksa apakah terjadi kesalahan normalisasi (`[-1, 1]` vs `[0, 1]`), cek label noisy di dataset, tambahkan *fine-tuning* 40 layer atas dengan `lr=1e-5` dan `class_weight`. |
| **R-03** | Ukuran model `.keras` melebihi batas GitHub (100 MB) | Sedang | Rendah | MobileNetV2 normalnya hanya ~10–18 MB. Namun jika melebihi batas atau ingin sangat ringan, gunakan Git LFS atau ekspor `.tflite` (~4–9 MB). |
| **R-04** | Perbedaan hasil prediksi Colab vs web Flask | Tinggi | Sedang | Gunakan fungsi `preprocess_image()` yang sama persis (`src/preprocessing.py`), perhatikan urutan channel `RGB` dan `exif_transpose`. |
| **R-05** | Kamera tidak bisa dibuka di HP/browser karena bukan HTTPS | Sedang | Sedang | Akses lewat `https://` (mis. Cloudflare Tunnel) atau `localhost`. Sediakan cadangan "Pilih dari Galeri" bila izin kamera ditolak. |
| **R-06** | Akurasi model di foto HP lebih rendah daripada di test set (data latih berlatar polos, ±2.500 citra) | Tinggi | Tinggi | Tambah data realistis (mis. RealWaste, foto sendiri), augmentasi lebih kuat, latih ulang; tampilkan peringatan jika confidence di bawah ambang. |

---

## 5. Definition of Done (DoD) Setiap Tugas

Sebuah tugas pada proyek ini baru dianggap **Selesai (Done)** apabila:
1. Kode atau notebook dapat dijalankan ulang (*reproducible*) tanpa path absolut lokal yang hanya ada di komputer satu orang (gunakan path relatif atau konfigurasi terpusat).
2. Tidak ada kredensial sensitif (`kaggle.json`, token API, password) yang tersimpan di dalam kode atau riwayat Git.
3. Hasil pengujian atau metrik dicatat secara jujur sesuai output aktual (bukan angka perkiraan).
4. Perubahan pada pipeline data atau model langsung diperbarui pada dokumentasi terkait (`DESIGN.md` / `README.md`).

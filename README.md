# RanVision AI — Sistem Klasifikasi Jenis Sampah Menggunakan Metode Deep Learning Berbasis Computer Vision

> **Proyek Kecerdasan Buatan (KCB)** — Implementasi *Transfer Learning* **MobileNetV2** dan *Baseline* **Convolutional Neural Network (CNN)** menggunakan **TensorFlow + Keras**, **OpenCV**, **Kaggle**, **Google Colab**, dan **Flask** untuk klasifikasi otomatis jenis sampah dari foto (unggahan atau kamera).

---

## Daftar Isi

1. [Latar Belakang Proyek](#1-latar-belakang-proyek)
2. [Tujuan & Kontribusi Proyek](#2-tujuan--kontribusi-proyek)
3. [Teknologi yang Digunakan (Tech Stack)](#3-teknologi-yang-digunakan-tech-stack)
4. [Arsitektur Sistem Secara Ringkas](#4-arsitektur-sistem-secara-ringkas)
5. [Taksonomi Kelas Sampah & Panduan Penanganan](#5-taksonomi-kelas-sampah--panduan-penanganan)
6. [Struktur Direktori Proyek](#6-struktur-direktori-proyek)
7. [Panduan Instalasi & Menjalankan Proyek](#7-panduan-instalasi--menjalankan-proyek)
8. [Alur Eksperimen & Target Kinerja Model](#8-alur-eksperimen--target-kinerja-model)
9. [Indeks Dokumentasi Proyek](#9-indeks-dokumentasi-proyek)
10. [Tim Pengembang & Konteks Akademik](#10-tim-pengembang--konteks-akademik)

---

## 1. Latar Belakang Proyek

Pengelolaan sampah merupakan tantangan lingkungan yang krusial di Indonesia maupun secara global. Tingginya volume timbulan sampah rumah tangga dan komersial tidak diimbangi oleh efisiensi pemilahan di tingkat sumber (*source separation*). Sebagian besar sampah yang sebenarnya memiliki nilai daur ulang—seperti plastik PET, kardus, kertas, kaca, dan logam—berakhir tercampur di Tempat Pemrosesan Akhir (TPA) bersama sampah organik dan residu, sehingga menurunkan kualitas material daur ulang serta mempercepat penuhnya kapasitas TPA.

Di sisi lain, pemilahan manual oleh manusia memerlukan waktu, tenaga kerja intensif, berisiko terhadap kesehatan pekerja, serta rentan terhadap inkonsistensi klasifikasi. Perkembangan **Kecerdasan Buatan (AI)** khususnya di bidang **Computer Vision** dan **Deep Learning** membuka peluang untuk membangun sistem pengenalan citra sampah secara otomatis, cepat, dan terukur.

Proyek **RanVision AI** (*Sistem Klasifikasi Jenis Sampah Menggunakan Metode Deep Learning Berbasis Computer Vision*) dirancang sebagai solusi end-to-end untuk:
1. Mengklasifikasikan citra sampah ke dalam kategori yang terstandarisasi menggunakan arsitektur **Convolutional Neural Network (CNN)** kustom sebagai *baseline* dan **MobileNetV2** (*Transfer Learning* + *Fine-Tuning*) sebagai model utama.
2. Memanfaatkan **OpenCV** untuk prapemrosesan citra, normalisasi pencahayaan, ekstraksi frame kamera/webcam, serta visualisasi *Explainable AI* (**Grad-CAM**) agar prediksi model dapat dijelaskan secara visual.
3. Menyajikan antarmuka web interaktif berbasis **Flask (HTML/CSS/JS)** yang dapat digunakan masyarakat umum, petugas bank sampah, maupun sebagai prototipe edukasi pemilahan sampah cerdas.

---

## 2. Tujuan & Kontribusi Proyek

### 2.1 Tujuan Utama
- **Akurasi Klasifikasi Tinggi:** Membangun model *Deep Learning* berbasis MobileNetV2 yang mampu mencapai akurasi validasi/uji minimal **90%** dan *Macro F1-Score* minimal **0.89** pada dataset klasifikasi sampah dari Kaggle.
- **Komparasi Ilmiah (Baseline vs Transfer Learning):** Melakukan studi komparatif terukur antara arsitektur CNN dibangun dari awal (*from scratch*) dengan model *Transfer Learning* MobileNetV2 pada aspek akurasi, kecepatan konvergensi, ukuran model, dan waktu inferensi.
- **Inferensi Cepat & Ringan:** Target latensi inferensi di bawah **150 ms per citra** di CPU. Hasil aktual MobileNetV2 ±206 ms (CPU Colab), sehingga belum tercapai.
- **Transparansi & Edukasi Pengguna:** Menyediakan *confidence score*, probabilitas 6 kelas, serta rekomendasi aksi pembuangan/daur ulang. Visualisasi **Grad-CAM** tersedia di notebook; integrasinya ke website adalah rencana lanjutan.

### 2.2 Ruang Lingkup Penerapan
- **Akademik (Mata Kuliah Kecerdasan Buatan / KCB):** Menjadi proyek terstruktur yang mencakup perumusan masalah AI, kurasi dataset, eksplorasi data (EDA), pelatihan model di Google Colab GPU, evaluasi metrik komprehensif, dan deployment aplikasi web.
- **Praktis & Edukatif:** Dapat dijalankan secara lokal dan dibagikan sementara lewat Cloudflare Tunnel; hosting permanen memerlukan server dengan RAM ≥ 2 GB (lihat `docs/DEPLOYMENT.md`).

---

## 3. Teknologi yang Digunakan (Tech Stack)

| Komponen | Teknologi / Library | Peran dalam Proyek |
| :--- | :--- | :--- |
| **Bahasa Pemrograman** | Python 3.10+ | Bahasa utama untuk seluruh pipeline data, pelatihan, dan antarmuka aplikasi. |
| **Platform Pelatihan** | Google Colab (GPU T4 / L4) | Lingkungan komputasi awan berbasis GPU untuk melatih model CNN dan MobileNetV2. |
| **Sumber Dataset** | Kaggle API (`kaggle`) | Pengunduhan dataset citra sampah terkurasi secara reproducible dan terotomasi. |
| **Framework Deep Learning** | TensorFlow 2.x + Keras | Pembangunan arsitektur CNN, pemuatan bobot pre-trained ImageNet MobileNetV2, pelatihan, callbacks, dan ekspor model (`.keras` / `.h5` / `.tflite`). |
| **Arsitektur Model** | Custom CNN & MobileNetV2 | Custom CNN sebagai baseline pembanding; MobileNetV2 (*Depthwise Separable Convolutions*) sebagai model produksi ringan dan akurat. |
| **Computer Vision** | OpenCV (`cv2`) & Pillow | Konversi ruang warna (`BGR` ↔ `RGB`), resizing proporsional, peningkatan kontras opsional (CLAHE), penangkapan frame webcam, serta rendering heatmap Grad-CAM. |
| **Evaluasi & Visualisasi** | Scikit-learn, Matplotlib, Seaborn | Perhitungan Confusion Matrix, Classification Report (Precision, Recall, F1-Score), ROC/PR analysis, dan kurva loss/accuracy. |
| **Antarmuka Web (UI)** | Flask + HTML/CSS/JS | Website untuk unggah/ambil foto, pratinjau, hasil klasifikasi 6 kelas, halaman performa model, dan panduan pemilahan. Endpoint `/predict` menjalankan model Keras. |

---

## 4. Arsitektur Sistem Secara Ringkas

Sistem dibagi menjadi dua alur besar: **Pipeline Pelatihan (Offline di Google Colab)** dan **Pipeline Inferensi (Online/Lokal di Flask)**.

```mermaid
flowchart LR
    subgraph Training["Pipeline Pelatihan (Google Colab GPU)"]
        A[Kaggle Dataset] --> B[Data Cleaning & Stratified Split 70/15/15]
        B --> C[OpenCV Preprocessing & Data Augmentation]
        C --> D1[Baseline Custom CNN]
        C --> D2[MobileNetV2 Transfer Learning + Fine-Tuning]
        D1 --> E[Evaluasi Komparatif & Confusion Matrix]
        D2 --> E
        E --> F[Ekspor Model Terbaik .keras + class_indices.json]
    end

    subgraph Inference["Pipeline Inferensi (Aplikasi Flask)"]
        G[Input Pengguna: Upload Citra / Foto Kamera] --> H[Preprocessing 224x224, float32 0-255]
        F --> I[TensorFlow Model Inference]
        H --> I
        I --> J[Probabilitas 6 Kelas]
        J --> L[Hasil + Rekomendasi Pemilahan]
    end
```

Penjelasan teknis mendalam mengenai arsitektur layer, strategi *2-stage fine-tuning*, dan pencegahan *data leakage* tersedia pada [DESIGN.md](DESIGN.md).

---

## 5. Taksonomi Kelas Sampah & Panduan Penanganan

Secara default, proyek ini mendukung konfigurasi **6 Kelas Standar (TrashNet / Garbage Classification)** yang dapat diperluas ke **12 Kelas** (lihat [docs/DATASET.md](docs/DATASET.md)):

| ID | Kelas (Dataset) | Nama Indonesia | Kategori Pengelolaan | Warna Tempat Sampah Umum | Rekomendasi Aksi |
| :---: | :--- | :--- | :--- | :--- | :--- |
| 0 | `cardboard` | Kardus | Anorganik (Daur Ulang) | Biru | Lipat rata, pastikan kering, setor ke Bank Sampah / pengepul kertas. |
| 1 | `glass` | Kaca | Anorganik (Daur Ulang) | Kuning / Abu-abu Khusus | Bilas bersih, pisahkan dari tutup logam, bungkus aman jika pecah sebelum disalurkan. |
| 2 | `metal` | Logam / Kaleng | Anorganik (Daur Ulang) | Kuning | Bilas sisa makanan/minuman, pipihkan kaleng aluminium/besi agar hemat ruang. |
| 3 | `paper` | Kertas | Anorganik (Daur Ulang) | Biru | Pisahkan kertas bersih dari kertas berminyak/tisu basah; ikat rapi untuk daur ulang. |
| 4 | `plastic` | Plastik | Anorganik (Daur Ulang) | Kuning | Kosongkan & bilas botol/wadah, lepas label jika perlu, remukkan untuk efisiensi volume. |
| 5 | `trash` | Residu / Lainnya | Residu (Non-Daur Ulang) | Merah / Abu-abu | Buang ke tempat sampah residu tertutup untuk diangkut ke TPA atau pengelolaan khusus. |

> **Catatan Extensibility:** Apabila menggunakan dataset Kaggle 12 kelas (menambahkan `biological`/organik, `battery`, `clothes`, `shoes`, `white-glass`, `green-glass`, `brown-glass`), sistem membaca daftar kelas secara dinamis dari file `class_indices.json` tanpa perlu mengubah kode logika UI.

---

## 6. Struktur Direktori Proyek

Struktur direktori berikut dirancang untuk memisahkan kode eksperimen pelatihan, modul inti yang dapat digunakan ulang (*reusable*), artefak model, dan aplikasi web Flask:

```text
RanVision AI/
├── configs/                       # Konfigurasi hyperparameter & path (config.yaml)
├── docs/                          # Dokumentasi teknis mendalam
│   ├── DATASET.md                 # Spesifikasi dataset Kaggle, EDA, & strategi split anti-leakage
│   ├── TRAINING_GUIDE.md          # Panduan lengkap pelatihan di Google Colab & eksperimen
│   ├── EVALUATION.md              # Protokol evaluasi metrik, error analysis, & Grad-CAM
│   ├── FLASK_APP.md               # Ringkasan aplikasi web Flask, endpoint, dan catatan teknis
│   └── DEPLOYMENT.md              # Menjalankan lokal, Cloudflare Tunnel, dan opsi hosting
├── notebooks/                     # Notebook Google Colab (.ipynb)
│   ├── 01_eda_and_data_prep.ipynb
│   ├── 02_baseline_cnn_training.ipynb
│   └── 03_mobilenetv2_finetuning_eval.ipynb
├── src/                           # Modul Python (preprocessing, model_builder, gradcam sudah ada)
│   ├── preprocessing.py           # Pipeline OpenCV preprocessing yang identik antara training & inferensi
│   ├── model_builder.py           # Definisi Custom CNN & MobileNetV2 Transfer Learning
│   ├── gradcam.py                 # Implementasi Grad-CAM & overlay OpenCV
│   └── waste_advisor.py           # (Belum dibuat) Mapping kelas ke edukasi 3R
├── app/                           # Aplikasi web Flask
│   ├── app.py                     # Server Flask: route "/", "/predict", "/metrics"
│   ├── templates/index.html       # Halaman web (Klasifikasi, Performa Model, Panduan)
│   └── static/                    # styles.css, script.js, images/
├── models/                        # Artefak model: .keras, class_indices.json, metrics_summary.json, eval_assets/
├── data/                          # Direktori dataset lokal (di-ignore oleh Git)
├── .gitignore                     # Daftar file/folder yang dikecualikan dari Git
├── requirements.txt               # Dependensi Python proyek
├── README.md                      # Gambaran umum proyek (file ini)
├── PRD.md                         # Product Requirements Document (Kebutuhan Produk)
├── DESIGN.md                      # System & Architecture Design Document
├── PLAN.md                        # Rencana Kerja, WBS, Jadwal, & Manajemen Risiko
└── SKILLS.md                      # Matriks Kompetensi KCB, Standar Coding ML, & Playbook Teknis
```

---

## 7. Panduan Instalasi & Menjalankan Proyek

### 7.1 Prasyarat Sistem
- Python **3.10–3.12**. Model dilatih dengan TensorFlow 2.21, jadi pasang TensorFlow versi terbaru agar file `.keras` dapat dimuat.
- Git dan Virtual Environment (`venv` atau `conda`).
- Akun **Kaggle** (untuk mengunduh dataset via API token `kaggle.json`).
- Akun **Google** (untuk mengakses **Google Colab** GPU saat pelatihan model).

### 7.2 Setup Lingkungan Lokal (Windows PowerShell)
```powershell
# 1. Clone atau masuk ke direktori proyek
cd "f:\RanVision AI"

# 2. Buat dan aktifkan virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Untuk menjalankan website saja cukup paket berikut
pip install flask pillow numpy tensorflow

# (Untuk notebook/pelatihan lokal: pip install -r requirements.txt)
```

### 7.3 Pengunduhan Dataset dari Kaggle
1. Masuk ke akun Kaggle Anda → **Settings** → bagian **API** → klik **Create New Token** untuk mengunduh `kaggle.json`.
2. Letakkan `kaggle.json` di `%USERPROFILE%\.kaggle\kaggle.json` (Windows) atau `~/.kaggle/kaggle.json` (Linux/Colab).
3. Unduh dataset menggunakan CLI (detail lengkap di [docs/DATASET.md](docs/DATASET.md)):
```powershell
kaggle datasets download -d asdasdasasdas/garbage-classification -p data/raw --unzip
```

### 7.4 Pelatihan Model di Google Colab
Pelatihan model dilakukan di Google Colab agar mendapatkan akselerasi GPU (NVIDIA T4 16GB):
1. Buka notebook pelatihan di Google Colab dan pastikan **Runtime → Change runtime type → T4 GPU**.
2. Ikuti langkah-langkah terstruktur pada [docs/TRAINING_GUIDE.md](docs/TRAINING_GUIDE.md) untuk menjalankan prapemrosesan, melatih *Baseline CNN*, melatih *MobileNetV2 (Feature Extraction + Fine-Tuning)*, dan mengekspor model ke folder `models/`.

### 7.5 Menjalankan Aplikasi Web (Flask)
Setelah artefak model (`mobilenetv2_waste_best.keras`, `class_indices.json`, `metrics_summary.json`) tersedia di folder `models/`. Tanpa file `.keras`, aplikasi berjalan dalam **mode demo** (prediksi acak, hanya untuk uji tampilan):
```powershell
python app/app.py
```
Buka `http://127.0.0.1:5000` di browser. Untuk demo publik sementara dan opsi hosting, lihat [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

---

## 8. Alur Eksperimen & Target Kinerja Model

Untuk memastikan validitas ilmiah pada proyek Kecerdasan Buatan (KCB), pengujian dilakukan secara bertahap dengan metrik target berikut:

| Skenario Eksperimen | Arsitektur | Resolusi Input | Target Akurasi Test | Target Macro F1 | Target Latensi CPU |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Eksperimen 1 (Baseline)** | Custom 4-Block CNN | `224 × 224 × 3` | ≥ 75% | ≥ 0.72 | < 60 ms |
| **Eksperimen 2 (Frozen Base)** | MobileNetV2 (ImageNet, frozen) + Custom Head | `224 × 224 × 3` | ≥ 85% | ≥ 0.84 | < 120 ms |
| **Eksperimen 3 (Fine-Tuned)** | MobileNetV2 (Unfreeze top 30–50 layers) | `224 × 224 × 3` | **≥ 90%** | **≥ 0.89** | **< 120 ms** |

---

### 8.1 Hasil Aktual (Test Set, 379 citra)

| Model | Akurasi | Macro F1 | Latensi CPU | Ukuran |
| :--- | :---: | :---: | :---: | :---: |
| Baseline Custom CNN | 70,2% | 0,674 | 57,6 ms | 4,9 MB |
| **MobileNetV2 (fine-tuned)** | **85,5%** | **0,827** | 205,8 ms | 25,7 MB |

MobileNetV2 unggul +15,3 poin akurasi dari CNN, tetapi **belum mencapai target** 90% (akurasi), 0,89 (macro F1), dan 150 ms (latensi). Kelas `trash` paling lemah (F1 0,632). Analisis lengkap dan rencana perbaikan ada di [docs/EVALUATION.md](docs/EVALUATION.md).

---

## 9. Indeks Dokumentasi Proyek

Seluruh dokumentasi proyek disusun secara lengkap dan modular agar mudah dipelajari baik untuk pengembangan teknis maupun penyusunan laporan akademik KCB:

- **[PRD.md](PRD.md)** — Dokumen kebutuhan produk: latar belakang masalah, persona pengguna, *user stories*, kebutuhan fungsional (FR), kebutuhan non-fungsional (NFR), KPI, batasan, dan kriteria penerimaan.
- **[DESIGN.md](DESIGN.md)** — Dokumen desain arsitektur sistem: arsitektur end-to-end, pipeline OpenCV, spesifikasi matematis & layer CNN vs MobileNetV2, strategi *fine-tuning*, Grad-CAM, desain modul Python, dan wireframe UI.
- **[PLAN.md](PLAN.md)** — Rencana pelaksanaan proyek (*Work Breakdown Structure*), lini masa 6 fase, dependensi tugas, daftar risiko & mitigasi, serta *Definition of Done*.
- **[SKILLS.md](SKILLS.md)** — Peta kompetensi teknis KCB, standar rekayasa Machine Learning (*coding rules* & anti-pitfall), serta *troubleshooting playbook* untuk Colab, TensorFlow, OpenCV, dan Flask.
- **[docs/DATASET.md](docs/DATASET.md)** — Panduan kurasi dataset Kaggle, skema taksonomi kelas, protokol *Stratified Split* tanpa kebocoran data, penanganan *class imbalance*, dan daftar periksa EDA.
- **[docs/TRAINING_GUIDE.md](docs/TRAINING_GUIDE.md)** — Panduan langkah demi langkah pelatihan di Google Colab, konfigurasi hyperparameter, callback Keras, pelacakan eksperimen, dan ekspor artefak.
- **[docs/EVALUATION.md](docs/EVALUATION.md)** — Metodologi evaluasi model, analisis *Confusion Matrix*, interpretasi *Grad-CAM*, serta pengujian bias & kondisi pencahayaan ekstrem.
- **[docs/FLASK_APP.md](docs/FLASK_APP.md)** — Ringkasan aplikasi web Flask: struktur, endpoint, catatan teknis (normalisasi di dalam model, urutan kelas), dan fitur yang belum dibuat.
- **[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)** — Menjalankan website di lokal, demo publik dengan Cloudflare Tunnel, dan pilihan hosting permanen.

---

## 10. Tim Pengembang & Konteks Akademik

### Tim Pengembang

| No. | Nama | GitHub |
| --- | --- | --- |
| 1 | Naufal Azka Putra A | [@Valsyss](https://github.com/Valsyss) |
| 2 | Muhammad Arif Rahman | [@arfrhmn21](https://github.com/arfrhmn21) |
| 3 | Rangga Saputra | |

- **Nama Proyek:** RanVision AI — *Sistem Klasifikasi Jenis Sampah Menggunakan Metode Deep Learning Berbasis Computer Vision*
- **Bidang:** Kecerdasan Buatan (KCB) / *Deep Learning* / *Computer Vision*
- **Status Proyek:** Model terlatih (MobileNetV2 85,5%) dan website Flask berjalan; tahap perbaikan model dan fitur lanjutan
- **Lisensi:** MIT License (Direkomendasikan untuk proyek akademik dan edukasi terbuka)

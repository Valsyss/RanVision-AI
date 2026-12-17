# Matriks Kompetensi, Standar Rekayasa & Playbook Teknis (SKILLS.md)
## Sistem Klasifikasi Jenis Sampah Menggunakan Metode Deep Learning Berbasis Computer Vision (RanVision AI)

**Versi Dokumen:** 1.0.0  
**Fungsi Dokumen:** Panduan keahlian teknis yang dibutuhkan proyek Kecerdasan Buatan (KCB), standar penulisan kode *Machine Learning* (*best practices* & *anti-patterns*), serta *troubleshooting playbook* untuk pengembang maupun asisten AI.

---

## 1. Peta Kompetensi Teknis Proyek (Domain & Tech Stack)

Untuk membangun **RanVision AI** secara menyeluruh dan siap dipertanggungjawabkan secara akademik maupun praktis, berikut adalah 8 pilar kompetensi inti beserta indikator penguasaannya:

### 1.1 Python & Modular Software Engineering
- **Keterampilan:** Pengelolaan virtual environment (`venv`), pemisahan kode riset (`.ipynb`) dan modul produksi (`src/*.py`), type hinting, penanganan eksepsi (`try/except`), dan pengelolaan konfigurasi eksternal.
- **Implementasi di Proyek:** Memastikan logika preprocessing tidak duplikat antara notebook Colab dan aplikasi web Flask.

### 1.2 Akuisisi & Kurasi Dataset (Kaggle & Manajemen Data)
- **Keterampilan:** Konfigurasi `kaggle.json`, penggunaan `kaggle` CLI, verifikasi integritas citra, deteksi duplikat (hashing), serta *Stratified Train/Val/Test Splitting*.
- **Implementasi di Proyek:** Menjaga agar tidak ada kebocoran data (*data leakage*) antara set pelatihan dan set pengujian.

### 1.3 Computer Vision & Prapemrosesan Citra (OpenCV + Pillow)
- **Keterampilan:** Pemahaman ruang warna (`BGR`, `RGB`, `HSV`, `CIE LAB`), manipulasi dimensi/interpolasi (`INTER_AREA`, `INTER_LINEAR`), koreksi orientasi EXIF, peningkatan kontras lokal (**CLAHE**), dan menggambar anotasi/overlay pada frame video.
- **Implementasi di Proyek:** Menstandarkan citra dari berbagai kamera/file sebelum masuk ke tensor TensorFlow, serta merender heatmap Grad-CAM.

### 1.4 Deep Learning & Arsitektur CNN (TensorFlow + Keras)
- **Keterampilan:** Memahami operasi konvolusi, *padding*, *stride*, *pooling*, fungsi aktivasi (ReLU, Softmax), `BatchNormalization`, `Dropout`, regularisasi L2, dan `GlobalAveragePooling2D`.
- **Implementasi di Proyek:** Merancang model *Baseline Custom CNN* yang sehat sebagai pembanding ilmiah terhadap *Transfer Learning*.

### 1.5 Transfer Learning & Fine-Tuning (MobileNetV2)
- **Keterampilan:** Memahami arsitektur *Inverted Residual* & *Depthwise Separable Convolution*, perbedaan *Feature Extraction* (backbone frozen) vs *Fine-Tuning* (unfreeze top layers dengan *learning rate* rendah), serta penanganan khusus `BatchNormalization` saat fine-tuning.
- **Implementasi di Proyek:** Mencapai akurasi ≥ 90% pada dataset sampah berukuran menengah dengan ukuran model ringan (~14 MB).

### 1.6 Pelatihan di Cloud GPU (Google Colab)
- **Keterampilan:** Manajemen runtime GPU (T4/L4), mounting Google Drive untuk persistensi checkpoint, optimasi `tf.data` (`cache`, `prefetch`, `AUTOTUNE`), serta pemakaian callbacks (`ModelCheckpoint`, `EarlyStopping`, `ReduceLROnPlateau`).
- **Implementasi di Proyek:** Mencegah kehilangan progres training akibat limit sesi Colab dan menghindari bottleneck I/O saat membaca ribuan gambar.

### 1.7 Evaluasi Model & Explainable AI (Scikit-learn & Grad-CAM)
- **Keterampilan:** Menginterpretasikan *Confusion Matrix*, perbedaan *Precision vs Recall vs Macro F1-Score*, mendiagnosis *overfitting* vs *underfitting* dari kurva loss, serta mengimplementasikan **Grad-CAM** via `tf.GradientTape`.
- **Implementasi di Proyek:** Membuktikan bahwa model memfokuskan perhatian pada tekstur/bentuk sampah dan bukan latar belakang.

### 1.8 Deployment Aplikasi Web Interaktif (Flask)
- **Keterampilan:** Membuat server Flask dengan endpoint `POST /predict`, memuat model Keras sekali saat server mulai, menangani unggah file (validasi tipe dan ukuran), mengakses kamera dari browser (`getUserMedia`, wajib HTTPS/localhost), dan membagikan demo publik sementara dengan Cloudflare Tunnel.
- **Implementasi di Proyek:** Menghadirkan website responsif (laptop dan HP) yang dapat didemokan secara lokal maupun lewat tautan publik.

---

## 2. Standar Rekayasa ML & Aturan Kode (*Engineering Guardrails*)

Aturan berikut **wajib dipatuhi** oleh seluruh kontributor (dan asisten pengkodean AI) selama mengerjakan proyek ini:

### 2.1 Aturan Anti-Kebocoran Data (*No Data Leakage*)
1. **Split Sebelum Augmentasi:** Pembagian data `train` / `val` / `test` **harus** dilakukan pada dataset asli **sebelum** augmentasi apa pun diterapkan. Jangan pernah melakukan augmentasi ke seluruh folder lalu membagi data—hal itu akan membuat versi mirip dari satu gambar muncul di `train` dan `test` sekaligus (menyebabkan akurasi palsu).
2. **Test Set Hanya Disentuh di Akhir:** `val` digunakan untuk memilih hyperparameter dan `EarlyStopping`. `test` hanya boleh dievaluasi **satu kali** per kandidat model final untuk pelaporan metrik akhir.

### 2.2 Aturan Konsistensi Prapemrosesan (*Training-Serving Parity*)
1. **Satu Sumber Kebenaran:** Jangan pernah menulis fungsi resizing/normalisasi yang berbeda antara Colab dan aplikasi web.
2. **Waspada BGR vs RGB:**
   - `cv2.imread()` / `cv2.VideoCapture()` → menghasilkan **BGR** → **wajib** `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)`.
   - `PIL.Image.open()` / `tf.keras.utils.load_img()` → menghasilkan **RGB**.
3. **Waspada Double Normalization pada MobileNetV2:**
   - MobileNetV2 Keras mengharapkan rentang piksel **`[-1, 1]`** (dihasilkan oleh `tf.keras.applications.mobilenet_v2.preprocess_input` dari input `[0, 255]`).
   - Jika `preprocess_input` sudah dimasukkan sebagai layer di dalam arsitektur model, maka input gambar dari `tf.data` atau server Flask harus berada di rentang **`[0, 255]`** (`float32`), **BUKAN** dibagi `255.0` terlebih dahulu!
   - Sebaliknya, jika model tidak menyertakan layer `preprocess_input` di dalamnya, maka pemanggil (baik training maupun web) wajib memanggil `mobilenet_v2.preprocess_input()` sebelum `model.predict()`.

### 2.3 Aturan Reproducibility & Manajemen Artefak
1. Tetapkan `SEED = 42` di awal setiap notebook (`random`, `np.random`, `tf.random`).
2. Setiap model yang diekspor **wajib** disertai file `class_indices.json` yang mencatat urutan indeks kelas secara eksplisit (karena urutan alfabetis folder di OS bisa berbeda jika tidak dikunci).
3. Jangan pernah melakukan `git add kaggle.json` atau menyimpan API key di kode.

### 2.4 Aturan Kualitas Aplikasi Web (Flask)
1. **Muat Model Sekali:** Model TensorFlow dimuat satu kali saat server mulai (bukan di dalam fungsi `/predict`) agar tidak di-load ulang pada setiap permintaan.
2. **Gunakan `opencv-python-headless`:** Pada `requirements.txt` untuk server/cloud deployment, gunakan `opencv-python-headless` agar tidak bentrok dengan lingkungan tanpa GUI (`X11/GTK`).
3. **Sertakan Fallback Confidence:** Jika `max(probabilities) < threshold`, tampilkan peringatan ketidakpastian secara jelas kepada pengguna.

---

## 3. Playbook Penanganan Masalah (*Troubleshooting Skills*)

Gunakan panduan cepat ini apabila menemui kendala teknis selama pengembangan:

| Gejala Masalah | Akar Penyebab Umum | Solusi Konkret |
| :--- | :--- | :--- |
| **Prediksi di website selalu salah/ngaco padahal di Colab akurasi 85%+** | 1) Input web masih format `BGR` dari OpenCV.<br>2) Terjadi *double normalization* (`img/255` lalu masuk ke `preprocess_input`).<br>3) Urutan label di `class_indices` terbalik. | Samakan persis fungsi `preprocess` di `src/preprocessing.py`. Cetak `img.min(), img.max()` dan `img.shape` sebelum `model.predict()`. Cocokkan indeks output softmax dengan `class_indices.json`. |
| **Val accuracy jauh lebih rendah daripada Train accuracy (mis. Train 98%, Val 72%)** | *Overfitting* parah pada dataset kecil/menengah. | Tambah variasi augmentasi data, naikkan `Dropout` (0.35–0.5), tambahkan L2 regularization, aktifkan `EarlyStopping`, dan pastikan tidak terlalu banyak layer MobileNetV2 yang di-unfreeze. |
| **Saat Fine-Tuning MobileNetV2, Val accuracy langsung anjlok drastis** | 1) Learning rate terlalu besar (mis. `1e-3`).<br>2) Layer `BatchNormalization` ikut ter-update dengan batch kecil. | Turunkan learning rate menjadi `1e-5` atau `5e-6`. Kunci seluruh layer `BatchNormalization` di dalam `base_model` (`layer.trainable = False` untuk `isinstance(layer, tf.keras.layers.BatchNormalization)`). |
| **Error `OutOfMemoryError (OOM)` di GPU Google Colab** | `batch_size` terlalu besar atau gambar berukuran asli dimuat penuh ke RAM sebelum resize. | Turunkan `BATCH_SIZE` dari 64 ke 32 atau 16; pastikan dataset di-resize ke `224x224` saat loading; panggil `tf.keras.backend.clear_session()` antar eksperimen model. |
| **Kelas minoritas (misal `trash`) hampir selalu diprediksi sebagai `plastic` atau `paper`** | Ketidakseimbangan jumlah sampel (*class imbalance*) + kemiripan visual. | Hitung dan terapkan `class_weight` pada `model.fit()`, perbanyak augmentasi khusus untuk kelas minoritas, dan evaluasi menggunakan *Macro F1-Score*. |
| **Website lambat pada setiap prediksi** | Model dimuat ulang pada setiap permintaan `/predict`. | Muat model di level modul (saat server mulai), bukan di dalam fungsi route. |
| **Tombol kamera tidak bekerja di HP** | Halaman dibuka lewat `http://` biasa; browser memblokir kamera. | Buka lewat `https://` (mis. Cloudflare Tunnel) atau `localhost`; sediakan cadangan "Pilih dari Galeri". |
| **Website menampilkan tag "demo" dan hasil acak** | File `models/mobilenetv2_waste_best.keras` belum ada atau gagal dimuat (mis. beda versi TensorFlow). | Letakkan file di `models/`, pasang TensorFlow versi terbaru, dan baca pesan error di terminal. |
| **Error `ImportError: libGL.so.1: cannot open shared object file` saat deploy** | Menggunakan `opencv-python` biasa di server Linux headless tanpa paket sistem OpenGL. | Ganti ke `opencv-python-headless` dan pasang `libgl1` serta `libglib2.0-0` di server (apt). |
| **Grad-CAM menghasilkan heatmap kosong / all-zero** | Nama layer konvolusi terakhir tidak ditemukan atau fungsi aktivasi softmax meredam gradien. | Pada MobileNetV2 Keras standar, gunakan layer `out_relu`. Jika menggunakan model bertingkat (*nested functional model*), akses layer dari `base_model.get_layer("out_relu")` atau bangun graf Grad-CAM melalui `model.get_layer("mobilenetv2_1.00_224")`. |

---

## 4. Checklist Kesiapan Teknis Sebelum Demo / Sidang KCB

- [ ] Apakah hasil metrik di `README.md` dan halaman Performa Model di website cocok 100% dengan output notebook `03_mobilenetv2_finetuning_eval.ipynb`?
- [ ] Apakah perbandingan **Baseline CNN** vs **MobileNetV2** menggunakan **Test Set yang sama persis**?
- [ ] Apakah website Flask sudah diuji dengan foto kamera sungguhan (bukan hanya foto dari folder Test Set)?
- [ ] Apakah toggle **Grad-CAM** menghasilkan visualisasi yang masuk akal dan menyorot objek sampah?
- [ ] Apakah `kaggle.json` dan file dataset mentah sudah dipastikan **tidak** ter-commit ke Git?

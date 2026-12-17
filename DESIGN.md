# System & Architecture Design Document (DESIGN.md)
## Sistem Klasifikasi Jenis Sampah Menggunakan Metode Deep Learning Berbasis Computer Vision (RanVision AI)

**Versi Dokumen:** 1.1.0 (antarmuka Flask; sesuai implementasi aktual)  
**Target Sistem:** Pipeline Pelatihan (Google Colab + Kaggle + TensorFlow/Keras) & Aplikasi Inferensi (Flask + HTML/CSS/JS)

---

## 1. Tinjauan Arsitektur End-to-End

Arsitektur **RanVision AI** mengusung pemisahan tegas antara **Training Plane** (komputasi intensif di Google Colab GPU) dan **Inference Plane** (aplikasi web ringan berbasis Flask di CPU). Jembatan antara kedua lingkungan tersebut adalah **Kontrak Artefak Model** dan **Kontrak Prapemrosesan Citra** yang identik.

```mermaid
flowchart TB
    subgraph DataLayer["1. Data & Curation Layer"]
        KAG[Kaggle Dataset API] --> RAW[Data Mentah]
        RAW --> VAL_IMG[Validasi Integritas Citra & Deduplikasi]
        VAL_IMG --> SPLIT[Stratified Split: 70% Train / 15% Val / 15% Test]
    end

    subgraph TrainingLayer["2. Training & Experimentation Layer (Google Colab T4 GPU)"]
        SPLIT --> PREP_TR[OpenCV / Keras Preprocessing + Train-only Augmentation]
        PREP_TR --> M_CNN[Model A: Baseline Custom CNN]
        PREP_TR --> M_MNV2[Model B: MobileNetV2 Transfer Learning + Fine-Tuning]
        M_CNN --> EVAL[Evaluasi pada Test Set: Confusion Matrix, F1, Latency]
        M_MNV2 --> EVAL
        EVAL --> EXP[Ekspor Artefak: .keras, .tflite, class_indices.json, metrics.json]
    end

    subgraph InferenceLayer["3. Inference & Presentation Layer (Flask + HTML/CSS/JS)"]
        EXP --> CACHE["app/app.py: Load Model & class_indices.json saat server mulai"]
        UI_IN[Input: Upload File / Foto Kamera, lewat Pratinjau lalu Analisis] --> PREP_INF[app.py: EXIF fix -> RGB -> Resize 224x224 -> float32 0-255]
        CACHE --> PRED[Model Predict & Softmax Probabilities]
        PREP_INF --> PRED
        PRED --> LOGIC[Ranking Probabilitas 6 Kelas]
        LOGIC --> ADV[Edukasi & Rekomendasi Pemilahan per Kelas]
        ADV --> UI_OUT[Halaman Hasil Interaktif Flask]
        PREP_INF -.-> GCAM[Rencana: src/gradcam.py Grad-CAM + Ambang 60% + Riwayat CSV]
        GCAM -.-> UI_OUT
    end
```

---

## 2. Desain Pipeline Data & Prapemrosesan Citra (OpenCV + Keras)

Konsistensi data antara tahap pelatihan dan inferensi adalah faktor paling krusial dalam sistem *Computer Vision*.

### 2.1 Spesifikasi Input Standar
- **Dimensi Input Tensor:** `(Batch, 224, 224, 3)` dengan tipe data `float32`.
- **Urutan Channel Warna:** **RGB** (*Red, Green, Blue*).
  - **Perhatian Teknis OpenCV:** `cv2.imread()` dan `cv2.VideoCapture()` menghasilkan array dalam format **BGR**. Oleh karena itu, setiap pembacaan citra via OpenCV **wajib** segera dikonversi dengan `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)`. Jika menggunakan `PIL.Image`, konversi dengan `img.convert("RGB")`.

### 2.2 Strategi Resizing (*Aspect-Ratio Preserving* vs *Direct Resize*)
Terdapat dua opsi resizing, dan proyek ini menetapkan standar berikut:
1. **Standard Resize dengan `INTER_AREA` / `INTER_LINEAR`:** Untuk downscaling citra resolusi besar ke `224 × 224`, gunakan `cv2.INTER_AREA` agar mengurangi artefak aliasing.
2. **Opsional Aspect-Ratio Padding (Letterbox):** Jika rasio aspek foto dari ponsel sangat memanjang (misalnya `9:16` atau `16:9`), *direct stretching* dapat mendistorsi bentuk botol plastik atau kaleng. Fungsi `preprocess_image(..., preserve_aspect=False/True)` pada `src/preprocessing.py` dapat mendukung *letterbox padding* berwarna abu-abu netral `(128, 128, 128)` bila diaktifkan secara konsisten baik di pelatihan maupun inferensi. Pada konfigurasi standar MobileNetV2, *direct resize* `224 × 224` digunakan sebagai default agar sejalan dengan pra-pelatihan ImageNet, dengan opsi *center crop* otomatis untuk frame kamera rasio lebar.

### 2.3 Peningkatan Kualitas Citra Opsional (OpenCV CLAHE)
Untuk kondisi foto dengan pencahayaan redup atau kontras rendah saat inferensi di web, pengguna dapat mengaktifkan fitur (rencana lanjutan, belum ada di website) **"Perbaikan Kontras Adaptif (CLAHE)"**:
1. Konversi citra RGB ke ruang warna **CIE LAB** (`cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)`).
2. Pisahkan channel `L`, `A`, `B`.
3. Terapkan `cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))` **hanya pada channel L (Luminance)** agar warna asli sampah tidak berubah drastis.
4. Gabungkan kembali channel dan konversi ke **RGB**.

### 2.4 Normalisasi Piksel per Arsitektur
Normalisasi dilakukan **secara spesifik** sesuai arsitektur model agar distribusi fitur cocok dengan bobot yang dipelajari:
- **Baseline Custom CNN:** Skala piksel ke rentang `[0.0, 1.0]` menggunakan `img / 255.0`.
- **MobileNetV2:** Menggunakan fungsi resmi `tf.keras.applications.mobilenet_v2.preprocess_input(img)`, yang menskalakan piksel dari `[0, 255]` ke rentang **`[-1.0, 1.0]`** dengan rumus:
  $$x_{norm} = \frac{x}{127.5} - 1.0$$

> **Aturan Keras (Anti-Bug):** Jangan pernah menaruh layer `Rescaling(1./255)` di dalam model MobileNetV2 jika fungsi pemanggil juga memanggil `mobilenet_v2.preprocess_input()`, karena akan menyebabkan *double normalization*. Desain proyek ini menetapkan bahwa normalisasi untuk MobileNetV2 dilakukan **di dalam lapisan preprocessing model atau secara eksplisit di `src/preprocessing.py` — dipilih SATU titik tunggal saja**. Rekomendasi desain: sertakan `tf.keras.applications.mobilenet_v2.preprocess_input` di dalam `Lambda` / layer awal model **atau** di fungsi `preprocess_for_model()` dan catat secara eksplisit di `model_metadata.json` (`"normalization": "mobilenet_v2_-1_to_1"`).

### 2.5 Strategi Augmentasi Data (Hanya pada Training Set)
Augmentasi diterapkan secara dinamis (*on-the-fly*) agar model tahan terhadap variasi dunia nyata:
- `RandomFlip("horizontal")` — Sampah dapat menghadap kiri atau kanan.
- `RandomRotation(0.15)` (±27°) — Sampah dapat difoto miring.
- `RandomZoom(0.15)` — Jarak kamera ke sampah bervariasi.
- `RandomTranslation(0.1, 0.1)` — Objek tidak selalu tepat di tengah frame.
- `RandomContrast(0.15)` & penyesuaian kecerahan ringan (`±15%`) — Mengakomodasi variasi pencahayaan ruangan dan luar ruangan.
- **Larangan Augmentasi:** Hindari distorsi warna ekstrem (*hue shift* besar) karena warna adalah sinyal penting (misalnya membedakan kardus cokelat vs kertas putih, atau botol kaca hijau vs bening).

---

## 3. Desain Arsitektur Deep Learning

Proyek ini membandingkan dua arsitektur secara objektif pada pembagian data (*split*) yang identik.

### 3.1 Model A: Baseline Custom CNN (From Scratch)
Bertujuan sebagai tolok ukur ilmiah (*baseline*) untuk membuktikan efektivitas fitur *Transfer Learning*.

```text
Input (224, 224, 3)
  └─> Rescaling(1./255)
  └─> Conv2D(32, (3,3), padding='same', activation='relu') -> BatchNormalization -> MaxPooling2D((2,2))
  └─> Conv2D(64, (3,3), padding='same', activation='relu') -> BatchNormalization -> MaxPooling2D((2,2))
  └─> Conv2D(128, (3,3), padding='same', activation='relu') -> BatchNormalization -> MaxPooling2D((2,2))
  └─> Conv2D(256, (3,3), padding='same', activation='relu') -> BatchNormalization -> MaxPooling2D((2,2))
  └─> GlobalAveragePooling2D()
  └─> Dropout(0.4)
  └─> Dense(128, activation='relu')
  └─> Dropout(0.3)
  └─> Dense(num_classes, activation='softmax')
```
- **Keunggulan desain:** Menggunakan `GlobalAveragePooling2D()` sebagai pengganti `Flatten()` untuk menekan jumlah parameter secara drastis dan mengurangi risiko overfitting pada dataset berukuran ribuan citra.
- **Estimasi Parameter:** ~500K – 1.2M parameter terlatih dari nol.

### 3.2 Model B: MobileNetV2 (Transfer Learning + Fine-Tuning) — Model Utama
**MobileNetV2** dipilih karena memanfaatkan blok **Inverted Residual with Linear Bottleneck** dan **Depthwise Separable Convolutions**, yang memangkas operasi komputasi (*FLOPs*) hingga 8–9 kali lebih ringan dibanding konvolusi standar sambil mempertahankan akurasi representasi visual yang tinggi.

#### Struktur Kepala Klasifikasi (*Classification Head*)
```text
Input (224, 224, 3)
  └─> mobilenet_v2.preprocess_input  [Rentang -1 s.d. 1]
  └─> Base Model: MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
        [Output feature map: (7, 7, 1280)]
  └─> GlobalAveragePooling2D()       [Output: (1280,)]
  └─> BatchNormalization()
  └─> Dropout(0.35)
  └─> Dense(256, activation='relu', kernel_regularizer=l2(1e-4))
  └─> Dropout(0.25)
  └─> Dense(num_classes, activation='softmax')
```

#### Strategi Pelatihan 2 Fase (*Two-Stage Training*)
1. **Fase 1 — Feature Extraction (Warm-Up Head):**
   - `base_model.trainable = False` (seluruh 154 layer MobileNetV2 dibekukan).
   - **Optimizer:** `Adam(learning_rate=1e-3)`.
   - **Loss:** `CategoricalCrossentropy(label_smoothing=0.05)` (atau `SparseCategoricalCrossentropy` jika label integer; *label smoothing* membantu mencegah model terlalu percaya diri pada label noisy).
   - **Durasi:** 10–15 epoch dengan `EarlyStopping(patience=4)`.
   - **Tujuan:** Melatih bobot layer *Dense* baru agar selaras dengan fitur ImageNet tanpa merusak filter pre-trained akibat gradien awal yang besar.

2. **Fase 2 — Fine-Tuning (Adaptasi Domain Sampah):**
   - `base_model.trainable = True`, lalu bekukan kembali layer awal dan buka **30–50 layer terakhir** (mulai sekitar `block_13` hingga `Conv_1`).
   - **Penting untuk BatchNormalization:** Layer `BatchNormalization` di dalam *base model* tetap dibiarkan dalam mode inferensi (`training=False`) atau dibekukan saat *fine-tuning* dengan batch size sedang agar statistik rata-rata dan varians ImageNet tidak rusak.
   - **Optimizer:** `Adam(learning_rate=1e-5)` (learning rate 100x lebih kecil!).
   - **Callbacks:** `ReduceLROnPlateau(factor=0.3, patience=2, min_lr=1e-7)`, `EarlyStopping(patience=5, restore_best_weights=True)`, `ModelCheckpoint(save_best_only=True, monitor='val_accuracy')`.
   - **Durasi:** 15–25 epoch.
   - **Tujuan:** Menyesuaikan fitur tingkat tinggi MobileNetV2 (tekstur plastik berkerut, serat kardus, kilau logam/kaca) khusus untuk domain citra sampah.

### 3.3 Penanganan Ketidakseimbangan Kelas (*Class Imbalance*)
Jika distribusi jumlah gambar antar kelas tidak seimbang (misalnya kelas `paper` 594 gambar sedangkan `trash` hanya 137 gambar pada TrashNet):
- Hitung bobot kelas otomatis menggunakan `sklearn.utils.class_weight.compute_class_weight('balanced', ...)` dan teruskan ke `model.fit(..., class_weight=class_weights)`.
- Evaluasi dilakukan menggunakan **Macro F1-Score** dan **Per-Class Recall**, bukan hanya *overall accuracy*, agar model tidak bias ke kelas mayoritas.

---

## 4. Desain Explainable AI: Grad-CAM dengan OpenCV

Untuk membuktikan secara visual bagian citra yang menentukan keputusan klasifikasi, sistem mengimplementasikan **Gradient-weighted Class Activation Mapping (Grad-CAM)**.

### 4.1 Alur Matematis & Implementasi
1. Identifikasi layer konvolusi terakhir pada backbone MobileNetV2: **`out_relu`** (dimensi output `7 × 7 × 1280`).
2. Buat sub-model Keras yang memetakan input citra ke dua output: `[conv_layer_output, final_predictions]`.
3. Gunakan `tf.GradientTape()` untuk menghitung gradien skor kelas target $y^c$ terhadap peta aktivasi konvolusi $A^k$:
   $$\alpha_k^c = \frac{1}{Z} \sum_i \sum_j \frac{\partial y^c}{\partial A_{ij}^k}$$
4. Hitung kombinasi linier berbobot dan terapkan ReLU:
   $$L_{\text{Grad-CAM}}^c = \text{ReLU}\left(\sum_k \alpha_k^c A^k\right)$$
5. Normalisasi heatmap ke rentang `[0, 1]`, lalu ubah ukuran heatmap dari `7 × 7` ke ukuran citra asli `(W, H)` menggunakan `cv2.resize()`.
6. Konversi ke skala `uint8` (`0–255`), terapkan peta warna **`cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)`** (konversi `BGR -> RGB`), lalu gabungkan dengan citra asli menggunakan `cv2.addWeighted(original_rgb, 0.6, colored_heatmap_rgb, 0.4, 0)`.

---

## 5. Desain Modul Kode & Antarmuka Aplikasi (`src/` & `app/`)

Pemisahan kode menjadi modul-modul kecil memastikan kemudahan pemeliharaan dan pengujian:

| Modul | Tanggung Jawab Utama | Fungsi / Kelas Kunci |
| :--- | :--- | :--- |
| `src/preprocessing.py` | Prapemrosesan citra OpenCV konsisten | `load_image_from_bytes()`, `apply_clahe()`, `preprocess_for_mobilenetv2()`, `preprocess_for_cnn()` |
| `src/model_builder.py` | Definisi arsitektur model untuk training | `build_baseline_cnn()`, `build_mobilenetv2()`, `unfreeze_top_layers()` |
| `src/gradcam.py` | Komputasi heatmap Grad-CAM & overlay | `make_gradcam_heatmap()`, `overlay_gradcam_on_image()` |
| `src/waste_advisor.py` | Basis pengetahuan edukasi 3R per kelas | `WASTE_INFO` dictionary, `get_waste_advice(label, confidence)` |
| `src/inference.py` | Pembungkus prediksi, Top-K, & thresholding | `WasteClassifier` class, `predict_image()`, `format_top_k()` |
| `app/app.py` | Server Flask + endpoint inferensi | Route `/`, `/predict`, `/metrics`; memuat model dan `class_indices.json` |
| `app/templates/index.html`, `app/static/` | Antarmuka web | Halaman Klasifikasi, Performa Model, Panduan Pemilahan |

### 5.1 Kontrak Artefak Model (`models/`)
Agar aplikasi web tidak bergantung pada hardcoded label, folder `models/` harus menyimpan kontrak minimal berikut:
1. `mobilenetv2_waste_best.keras` — File model Keras utama (arsitektur + bobot).
2. `class_indices.json` — Pemetaan indeks ke nama kelas, contoh:
   ```json
   {
     "0": "cardboard",
     "1": "glass",
     "2": "metal",
     "3": "paper",
     "4": "plastic",
     "5": "trash"
   }
   ```
3. `metrics_summary.json` — Ringkasan hasil evaluasi Test Set (akurasi, F1, latensi) untuk ditampilkan di halaman Performa Model (endpoint `/metrics`).
4. `eval_assets/` — Gambar `confusion_matrix_mobilenetv2.png`, `confusion_matrix_cnn.png`, `training_curves_mobilenetv2.png` dan lainnya untuk dokumentasi laporan.

---

## 6. Desain Antarmuka & Alur Interaksi (Flask)

Antarmuka berupa satu halaman web (HTML/CSS/JS) dengan tiga tampilan: **Klasifikasi Sampah**, **Performa Model**, dan **Panduan Pemilahan**. Di laptop, sidebar dapat dilipat menjadi rail ikon; di HP (≤ 768 px), sidebar menjadi menu geser dengan tombol ☰ yang tersembunyi saat scroll turun.

```text
Klasifikasi Sampah
+------------------------------------+  +--------------------------------+
| Panel Input                        |  | Hasil Prediksi Model           |
| - Dropzone (khusus laptop)         |  | - Pratinjau foto               |
| - Tombol [Mulai Deteksi]           |  | - Badge kategori + confidence  |
|     > Ambil Gambar (kamera)        |  | - Distribusi probabilitas      |
|     > Pilih dari Galeri            |  |   (6 kelas)                    |
| - 4 contoh gambar                  |  | - Rekomendasi pemilahan        |
+------------------------------------+  +--------------------------------+
```

### 6.1 Alur Input yang Diimplementasikan
1. Pengguna memilih gambar (drag & drop di laptop, atau menu **Mulai Deteksi** → *Ambil Gambar* / *Pilih dari Galeri*).
2. Muncul **pop-up pratinjau** berisi gambar, nama dan ukuran file, tombol buang, **Ganti Gambar** (memilih ulang lewat kamera atau galeri), dan **Analisis**.
3. Saat **Analisis** ditekan, gambar dikirim ke `POST /predict`; hasil ditampilkan dan halaman otomatis tergulir ke bagian hasil (di layar sempit).
4. Pengambilan foto memakai kamera perangkat (`getUserMedia`, dengan cadangan `<input capture>` bila tidak tersedia). Fitur kamera memerlukan HTTPS atau `localhost`.

### 6.2 Fitur yang Direncanakan (belum diimplementasikan)
Mode *live webcam* dengan pengiriman frame berkala, slider ambang keyakinan, toggle CLAHE dan Grad-CAM, serta riwayat sesi dengan ekspor CSV.

---

## 7. Penanganan Error & Kasus Tepi (*Edge Cases*)

| Kasus Tepi | Risiko | Strategi Penanganan Desain |
| :--- | :--- | :--- |
| Gambar berformat RGBA (PNG transparan) | Error shape `(H, W, 4)` saat masuk ke model `(224, 224, 3)` | Pada `load_image`, komposit background putih/abu-abu atau konversi eksplisit ke `RGB` 3-channel sebelum resizing. |
| Gambar bukan sampah (wajah, pemandangan) | Model dipaksa memilih salah satu dari 6 kelas sampah | Terapkan **Confidence Threshold (60%)** dan tampilkan peringatan *"Objek di luar kepercayaan minimum — pastikan hanya ada satu objek sampah yang jelas."* |
| File model `.keras` hilang di deployment | Aplikasi crash saat startup | Server mengecek keberadaan file model saat mulai; jika belum ada, aplikasi berjalan dalam **mode demo** (hasil acak, ditandai "demo") sambil mencetak pesan di terminal. |
| Orientasi EXIF foto HP terbalik | Foto terputar 90° sehingga akurasi turun | Gunakan `PIL.ImageOps.exif_transpose(image)` tepat setelah membuka file upload sebelum konversi ke NumPy/OpenCV. |

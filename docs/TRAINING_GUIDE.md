# Panduan Pelatihan Model di Google Colab (TRAINING_GUIDE.md)
## RanVision AI — Eksperimen Baseline CNN & MobileNetV2 Transfer Learning

**Versi Dokumen:** 1.0.0  
**Lingkungan Eksekusi:** Google Colab (Rekomendasi GPU: NVIDIA T4 16GB / L4)  
**Framework:** TensorFlow 2.x + Keras

---

## 1. Persiapan Lingkungan Google Colab

1. Buka [Google Colab](https://colab.research.google.com/) dan unggah atau buat notebook di folder proyek Google Drive Anda, misalnya `MyDrive/RanVision_AI/notebooks/`.
2. Aktifkan akselerator GPU:
   - Menu **Runtime → Change runtime type → Hardware accelerator: T4 GPU**.
3. Verifikasi GPU aktif pada cell pertama notebook:
   ```python
   import tensorflow as tf
   print("TensorFlow Version:", tf.__version__)
   gpus = tf.config.list_physical_devices("GPU")
   print("GPU Tersedia:", gpus)
   ```
4. Mount Google Drive agar checkpoint dan model akhir tidak hilang ketika sesi Colab berakhir:
   ```python
   from google.colab import drive
   drive.mount("/content/drive")
   ```
5. Tetapkan *Global Random Seed* di seluruh eksperimen untuk menjaga *reproducibility*:
   ```python
   import os, random
   import numpy as np
   import tensorflow as tf

   SEED = 42
   os.environ["PYTHONHASHSEED"] = str(SEED)
   random.seed(SEED)
   np.random.seed(SEED)
   tf.random.set_seed(SEED)
   ```

---

## 2. Konfigurasi Pipeline `tf.data` & Augmentasi

Untuk mempercepat pelatihan di GPU Colab, salin dataset terproses dari Google Drive ke disk lokal sementara Colab (`/content/data_processed`) sebelum pelatihan dimulai (membaca ribuan file kecil langsung dari Google Drive sangat lambat).

```python
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
AUTOTUNE = tf.data.AUTOTUNE

train_ds = tf.keras.utils.image_dataset_from_directory(
    "/content/data_processed/train",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=True,
    seed=SEED,
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    "/content/data_processed/val",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=False,
)

test_ds = tf.keras.utils.image_dataset_from_directory(
    "/content/data_processed/test",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=False,
)

class_names = train_ds.class_names
# Simpan class_indices.json segera agar tidak tertukar!
```

### Lapisan Augmentasi Keras (Diterapkan Hanya saat Training)
```python
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal", seed=SEED),
    tf.keras.layers.RandomRotation(0.15, seed=SEED),
    tf.keras.layers.RandomZoom(0.15, seed=SEED),
    tf.keras.layers.RandomTranslation(0.1, 0.1, seed=SEED),
    tf.keras.layers.RandomContrast(0.15, seed=SEED),
], name="train_augmentation")
```
> **Catatan Penting:** `image_dataset_from_directory` menghasilkan piksel `float32` dalam rentang **`[0.0, 255.0]`**. Pertahankan rentang ini masuk ke lapisan pertama model agar `Rescaling(1./255)` (untuk Custom CNN) atau `mobilenet_v2.preprocess_input` (untuk MobileNetV2) bekerja akurat tanpa *double scaling*.

---

## 3. Eksperimen 1: Melatih Baseline Custom CNN

Gunakan konfigurasi berikut sebagai tolok ukur dasar (*baseline*):
- **Arsitektur:** 4 blok `Conv2D (32→64→128→256) + BatchNorm + MaxPool2D` → `GlobalAveragePooling2D` → `Dropout(0.4)` → `Dense(128, relu)` → `Dropout(0.3)` → `Dense(num_classes, softmax)`.
- **Optimizer:** `Adam(learning_rate=1e-3)`
- **Loss:** `CategoricalCrossentropy(label_smoothing=0.05)`
- **Epochs:** Maksimal 35 epoch
- **Callbacks:**
  - `ModelCheckpoint("baseline_cnn_best.keras", monitor="val_accuracy", save_best_only=True)`
  - `EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True)`
  - `ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6)`

Catat hasil `val_accuracy`, `test_accuracy`, `test_macro_f1`, dan waktu training total ke tabel eksperimen.

---

## 4. Eksperimen 2: MobileNetV2 Transfer Learning (2 Tahap)

### Tahap 2A — Feature Extraction (Base Model Frozen)
1. Muat backbone `MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights="imagenet")`.
2. Tetapkan `base_model.trainable = False`.
3. Pasang kepala klasifikasi baru:
   - `GlobalAveragePooling2D()`
   - `BatchNormalization()`
   - `Dropout(0.35)`
   - `Dense(256, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(1e-4))`
   - `Dropout(0.25)`
   - `Dense(num_classes, activation="softmax")`
4. Kompilasi dengan `Adam(learning_rate=1e-3)` dan latih **12–15 epoch** dengan `class_weight=class_weights`.
5. Simpan checkpoint tahap 1 sebagai cadangan.

### Tahap 2B — Fine-Tuning (Unfreeze Top Layers)
1. Aktifkan `base_model.trainable = True`.
2. Bekukan seluruh layer kecuali **40 layer terakhir** (atau mulai dari layer `block_13_expand`), **serta pastikan seluruh layer `BatchNormalization` tetap dibekukan**:
   ```python
   base_model.trainable = True
   fine_tune_at = len(base_model.layers) - 40
   for i, layer in enumerate(base_model.layers):
       if i < fine_tune_at or isinstance(layer, tf.keras.layers.BatchNormalization):
           layer.trainable = False
   ```
3. **Wajib kompilasi ulang** model dengan learning rate sangat kecil: `Adam(learning_rate=1e-5)`.
4. Latih tambahan **15–25 epoch** (`initial_epoch=history_stage1.epoch[-1] + 1`) menggunakan:
   - `ModelCheckpoint("/content/drive/MyDrive/RanVision_AI/models/mobilenetv2_waste_best.keras", monitor="val_accuracy", save_best_only=True)`
   - `EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)`
   - `ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-7)`

---

## 5. Ekspor Artefak Model ke Lokal / Repositori

Setelah evaluasi pada Test Set selesai, ekspor dan unduh artefak berikut ke folder `models/` proyek Anda:
1. `mobilenetv2_waste_best.keras` — Model utama untuk website Flask.
2. `mobilenetv2_waste.tflite` (Opsional) — Model terkuantisasi float16 (~5 MB) untuk inferensi super ringan/mobile.
3. `class_indices.json` — Pemetaan indeks integer ke nama kelas (harus cocok dengan `train_ds.class_names`).
4. `metrics_summary.json` — Ringkasan metrik CNN vs MobileNetV2 untuk ditampilkan di halaman Performa Model website.
5. `eval_assets/` — Grafik `training_curves.png` dan `confusion_matrix_mobilenetv2.png`.

> **Verifikasi Pasca-Ekspor (Wajib):** Di sel terakhir Colab, muat kembali `mobilenetv2_waste_best.keras` dari disk dengan `tf.keras.models.load_model(...)` dan jalankan `model.evaluate(test_ds)` sekali lagi untuk memastikan model yang tersimpan tidak rusak dan menghasilkan akurasi yang persis sama!

---

## 6. Template Log Eksperimen (Isi Selama Pelatihan)

| Run ID | Model | Strategi | Batch Size | LR Stage 1 / Stage 2 | Val Acc Terbaik | Test Acc | Macro F1 | Catatan |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `EXP-01` | Custom CNN | From scratch + Aug | 32 | `1e-3` / - | 0,704 | 0,702 | 0,674 | Baseline; 31 epoch, label smoothing 0,05 |
| `EXP-02` | MobileNetV2 | Frozen Base Only | 32 | `1e-3` / - | 0,849 | - | - | Stage 1 (15 epoch); uji terpisah tidak dicatat |
| `EXP-03` | MobileNetV2 | Unfreeze top 40 + ClassWeight | 32 | `1e-3` / `1e-5` | 0,860 | 0,855 | 0,827 | Model final; 15 + 10 epoch |

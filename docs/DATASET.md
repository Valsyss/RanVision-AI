# Spesifikasi Dataset & Protokol Kurasi Data (DATASET.md)
## RanVision AI — Sistem Klasifikasi Jenis Sampah Berbasis Computer Vision

**Versi Dokumen:** 1.0.0  
**Sumber Dataset:** Kaggle Datasets  
**Target Pembagian:** 70% Training / 15% Validation / 15% Testing (*Stratified Split*)

---

## 1. Pilihan Dataset Kaggle yang Direkomendasikan

Proyek ini kompatibel dengan dua dataset populer dan teruji di Kaggle. Pilih salah satu sesuai kebutuhan kompleksitas kelas pada proyek Kecerdasan Buatan (KCB) Anda:

### Opsi A (Direkomendasikan sebagai Default): Garbage Classification — 6 Kelas (TrashNet Derivative)
- **Slug Kaggle:** `asdasdasasdas/garbage-classification` (atau dataset TrashNet standar 2.527 citra).
- **Jumlah Kelas:** 6 Kelas (`cardboard`, `glass`, `metal`, `paper`, `plastic`, `trash`).
- **Kelebihan:** Ukuran kompak (~45 MB), cepat diunduh dan dilatih di Google Colab T4 GPU (~5–10 menit per eksperimen), sangat ideal untuk studi komparasi CNN vs MobileNetV2.
- **Tantangan Dataset:** Jumlah sampel tidak seimbang (*imbalanced*), terutama kelas `trash` (~137 gambar) yang lebih sedikit dibanding `paper` (~594 gambar) dan `glass` (~501 gambar).

### Opsi B (Pengembangan Skala Lebih Luas): Garbage Classification — 12 Kelas
- **Slug Kaggle:** `mostafaabla/garbage-classification` (~15.150 citra).
- **Jumlah Kelas:** 12 Kelas (`paper`, `cardboard`, `biological`, `metal`, `plastic`, `green-glass`, `brown-glass`, `white-glass`, `clothes`, `shoes`, `batteries`, `trash`).
- **Kelebihan:** Mencakup sampah organik (`biological`) dan B3 ringan (`batteries`) serta jumlah data jauh lebih besar sehingga generalisasi dunia nyata lebih kuat.
- **Tantangan Dataset:** Kelas `clothes` jauh lebih besar (~5.325 gambar) dibanding `cardboard`/`plastic` (~891/~865 gambar), sehingga pembobotan kelas (*class weights*) atau *undersampling/oversampling* terkendali wajib diterapkan.

---

## 2. Profil Distribusi Kelas & Strategi Penanganan Ketidakseimbangan

### 2.1 Tabel Distribusi Referensi (Opsi A — 6 Kelas)
| Kelas | Estimasi Jumlah Sampel | Proporsi | Strategi Penanganan |
| :--- | :---: | :---: | :--- |
| `paper` | ~594 | ~23.5% | Mayoritas — bobot kelas normal (`< 1.0`) |
| `glass` | ~501 | ~19.8% | Cukup seimbang |
| `plastic` | ~482 | ~19.1% | Cukup seimbang |
| `cardboard` | ~403 | ~15.9% | Cukup seimbang |
| `metal` | ~410 | ~16.2% | Cukup seimbang |
| `trash` | ~137 | ~5.4% | **Minoritas** — terapkan `class_weight` lebih tinggi + augmentasi variatif |

### 2.2 Formula Pembobotan Kelas (*Class Weighting*)
Gunakan Scikit-learn untuk menghitung bobot secara proporsional terbalik terhadap frekuensi kelas pada **Training Set saja**:
$$w_c = \frac{N}{K \cdot n_c}$$
di mana $N$ adalah total sampel training, $K$ jumlah kelas, dan $n_c$ jumlah sampel kelas $c$. Implementasi:
```python
from sklearn.utils.class_weight import compute_class_weight
import numpy as np

weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(y_train),
    y=y_train,
)
class_weights = dict(enumerate(weights))
```

---

## 3. Tata Cara Pengunduhan via Kaggle API

### 3.1 Di Google Colab
```python
# 1. Instalasi library kaggle & upload kaggle.json (atau ambil dari Google Drive)
!pip install -q kaggle
!mkdir -p ~/.kaggle
!cp /content/drive/MyDrive/RanVision_AI/kaggle.json ~/.kaggle/
!chmod 600 ~/.kaggle/kaggle.json

# 2. Unduh dan ekstrak dataset (Opsi A: 6 kelas)
!kaggle datasets download -d asdasdasasdas/garbage-classification -p /content/data_raw --unzip
```

### 3.2 Di Lokal (Windows PowerShell)
```powershell
New-Item -ItemType Directory -Force "$env:USERPROFILE\.kaggle"
Copy-Item "path\to\kaggle.json" "$env:USERPROFILE\.kaggle\kaggle.json"
kaggle datasets download -d asdasdasasdas/garbage-classification -p data/raw --unzip
```

---

## 4. Protokol Data Cleaning & Anti-Leakage

Sebelum citra masuk ke model, jalankan tahapan pembersihan berikut pada notebook `01_eda_and_data_prep.ipynb`:

1. **Validasi Ekstensi & Integritas File:**
   - Terima hanya ekstensi `.jpg`, `.jpeg`, `.png`, `.webp`.
   - Buka setiap file menggunakan `cv2.imread()` **dan** `PIL.Image.verify()`. Jika hasilnya `None` atau memunculkan eksepsi, catat dan hapus/singkirkan file korup.
2. **Normalisasi Format Warna & Orientasi EXIF:**
   - Pastikan seluruh gambar memiliki 3 channel warna (`RGB`). Jika ada citra grayscale `(H, W, 1)` atau RGBA `(H, W, 4)`, konversi ke `RGB` saat preprocessing.
3. **Deteksi Duplikat Lintas Split (Wajib):**
   - Hitung **MD5 Hash** dari bytes file atau **Perceptual Hash (dHash/pHash)** sebelum melakukan split.
   - Jika dua file identik ditemukan di dalam dataset, simpan hanya satu salinan sebelum pembagian `train/val/test` agar gambar yang sama persis tidak muncul sekaligus di `train` dan `test`.
4. **Stratified Train / Validation / Test Split (70% / 15% / 15%):**
   - Gunakan `sklearn.model_selection.train_test_split(..., stratify=labels, random_state=42)` dua tahap:
     - Tahap 1: Pisahkan `train` (70%) dan `temp` (30%).
     - Tahap 2: Bagi `temp` (30%) sama rata menjadi `val` (15%) dan `test` (15%).
   - Simpan struktur akhir ke direktori:
     ```text
     data/processed/
     ├── train/<class_name>/*.jpg
     ├── val/<class_name>/*.jpg
     └── test/<class_name>/*.jpg
     ```

---

## 5. Checklist Exploratory Data Analysis (EDA)

Laporan EDA yang baik untuk proyek Kecerdasan Buatan (KCB) harus menjawab poin-poin berikut:
- [ ] **Jumlah total citra** sebelum dan sesudah pembersihan data korup/duplikat.
- [ ] **Bar chart distribusi kelas** untuk `train`, `val`, dan `test` (memastikan proporsi identik setelah *stratified split*).
- [ ] **Statistik resolusi citra** (min, median, max lebar & tinggi, serta rasio aspek dominan).
- [ ] **Grid visualisasi sampel acak** (minimal 4 gambar per kelas) beserta inspeksi visual apakah ada label yang terlihat keliru (*label noise*) atau latar belakang putih polos vs latar belakang nyata.
- [ ] **Analisis kecerahan & kontras** rata-rata per kelas sebagai dasar penentuan parameter augmentasi kecerahan dan CLAHE.

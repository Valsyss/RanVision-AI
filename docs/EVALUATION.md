# Protokol Evaluasi Model & Explainable AI (EVALUATION.md)
## RanVision AI — Metrik Ilmiah, Analisis Kesalahan & Grad-CAM

**Versi Dokumen:** 1.0.0  
**Tujuan:** Menetapkan standar penilaian objektif untuk membandingkan Baseline CNN dan MobileNetV2 serta memvalidasi keandalan visual melalui Grad-CAM.

---

## 1. Metrik Evaluasi Kuantitatif (Test Set)

Karena dataset sampah sering kali memiliki ketidakseimbangan jumlah sampel antar kelas, proyek ini melarang ketergantungan hanya pada *Overall Accuracy*. Seluruh kandidat model wajib dievaluasi dengan metrik berikut pada **Test Set (15% data yang belum pernah dilihat saat training maupun tuning)**:

1. **Overall Accuracy:** Proporsi total prediksi benar di seluruh kelas.
   $$\text{Accuracy} = \frac{\sum_{i=1}^{K} TP_i}{N_{\text{test}}}$$
2. **Per-Class Precision, Recall, dan F1-Score:**
   - **Precision:** Seberapa banyak prediksi kelas $c$ yang benar-benar merupakan kelas $c$ (penting agar sampah residu tidak salah masuk tong daur ulang bernilai tinggi).
   - **Recall:** Seberapa banyak sampah asli kelas $c$ yang berhasil terdeteksi oleh model (penting agar kelas minoritas seperti `trash` tidak terabaikan).
   - **F1-Score:** Rata-rata harmonik antara Precision dan Recall.
3. **Macro-Averaged F1-Score (Metrik Utama Penyeimbang):** Rata-rata aritmatika F1-Score dari setiap kelas tanpa mempertimbangkan jumlah sampel—memberi bobot setara pada kelas kecil maupun besar.
4. **Weighted-Averaged F1-Score:** Rata-rata F1-Score berbobot jumlah sampel per kelas.
5. **Confusion Matrix (Matriks Kebingungan):** Visualisasi heatmap $K \times K$ (baik nilai absolut maupun persentase ternormalisasi per baris/true label) untuk mengidentifikasi pasangan kelas yang paling sering tertukar.

---

## 2. Pengukuran Efisiensi Komputasi (CPU Benchmarking)

Selain akurasi, kelayakan sistem untuk aplikasi web Flask harus diukur melalui:
- **Total Parameter & Trainable Parameter:** Dibaca dari `model.count_params()`.
- **Ukuran File Artefak (MB):** Ukuran file `.keras` di disk.
- **Waktu Inferensi Rata-rata (Latency ms/image):** Diukur pada CPU lokal (bukan GPU Colab) dengan menjalankan 100 kali prediksi tunggal setelah 5 kali *warm-up*, lalu menghitung rata-rata serta persentil ke-95 (P95).

---

## 3. Analisis Kurva Pelatihan (Diagnosa Overfitting & Underfitting)

Setiap eksperimen wajib menyimpan plot kurva **Training vs Validation Accuracy** dan **Training vs Validation Loss** dari Stage 1 dan Stage 2:
- **Kondisi Sehat (*Good Fit*):** `train_loss` dan `val_loss` turun beriringan lalu stabil dengan selisih akurasi `< 5–8%`.
- **Overfitting:** `train_acc` terus naik mendekati 99% sementara `val_loss` mulai berbalik naik. Tindakan: tingkatkan Dropout, tambah variasi augmentasi, atau kurangi jumlah layer yang di-unfreeze.
- **Underfitting:** Baik `train_acc` maupun `val_acc` rendah (< 70%). Tindakan: cek apakah learning rate terlalu kecil, atau apakah terjadi kesalahan normalisasi input.

---

## 4. Protokol Error Analysis (Analisis Misklasifikasi)

Pada fase evaluasi, tampilkan **15–20 sampel gambar Test Set yang diprediksi salah** dengan probabilitas keyakinan tertinggi (*High-Confidence Errors*), lalu kategorikan penyebabnya:
1. **Kemiripan Material Visual:** Misalnya botol kaca bening vs botol plastik bening, atau kertas tebal vs kardus tipis.
2. **Label Noise pada Dataset Asli:** Gambar di dataset Kaggle memang ambigu atau salah folder sejak awal.
3. **Gangguan Latar Belakang (*Background Clutter*):** Objek sampah kecil di tengah meja bermotif ramai.
4. **Pencahayaan / Pantulan Berlebih (*Specular Highlight*):** Pantulan cahaya pada kaleng logam atau kaca.

Hasil *error analysis* ini menjadi bahan utama pembahasan pada bab hasil & kesimpulan laporan proyek Kecerdasan Buatan (KCB) serta dasar rekomendasi fitur CLAHE dan Confidence Threshold di aplikasi web.

---

## 5. Validasi Kualitatif dengan Grad-CAM

Untuk memastikan model tidak mengambil jalan pintas (*shortcut learning*, misalnya mengenali background meja putih daripada objek sampahnya), lakukan inspeksi **Grad-CAM** pada minimal 2 gambar benar dan 2 gambar salah dari tiap kelas:
- **Lulus Uji Visual:** Area berwarna merah/hangat pada heatmap OpenCV berpusat tepat pada badan objek sampah (misalnya tutup & lekukan botol plastik, lipatan serat kardus, atau kilau tepi kaleng).
- **Gagal Uji Visual (Perlu Perbaikan):** Area hangat justru berada di sudut kosong background atau watermark gambar. Jika terjadi, tambahkan augmentasi *random crop/translation* dan latih ulang.

---

## 6. Kriteria Kelayakan Model Produksi

Model MobileNetV2 dinyatakan layak dipasang sebagai model utama di `app/app.py` apabila:
1. `Test Accuracy` MobileNetV2 **≥ 90.0%** (dan minimal **+10% lebih tinggi** dibanding Baseline Custom CNN pada Test Set yang sama).
2. `Macro F1-Score` **≥ 0.89**, dengan tidak ada satu pun kelas yang memiliki F1-Score `< 0.75`.
3. Latensi inferensi rata-rata di CPU lokal **≤ 150 ms/gambar**.
4. Validasi visual Grad-CAM menunjukkan fokus aktivasi yang konsisten pada objek sampah.

---

## 7. Hasil Evaluasi Aktual (Test Set, 379 citra)

Sumber: `models/metrics_summary.json` (TensorFlow 2.21, Colab GPU; latensi diukur di CPU runtime notebook).

| Metrik | Baseline CNN | MobileNetV2 (fine-tuned) |
| :--- | :---: | :---: |
| Akurasi uji | 70,2% | **85,5%** |
| Macro F1 | 0,674 | **0,827** |
| Weighted F1 | 0,701 | 0,854 |
| Parameter total | 424 ribu | 2,59 juta |
| Ukuran file | 4,9 MB | 25,7 MB |
| Latensi CPU rata-rata | 57,6 ms | 205,8 ms |

Kenaikan akurasi MobileNetV2 terhadap CNN: **+15,3 poin**.

### 7.1 Metrik per kelas (MobileNetV2)

| Kelas | Precision | Recall | F1 | Jumlah uji |
| :--- | :---: | :---: | :---: | :---: |
| cardboard | 0,907 | 0,803 | 0,852 | 61 |
| glass | 0,912 | 0,827 | 0,867 | 75 |
| metal | 0,862 | 0,903 | 0,882 | 62 |
| paper | 0,842 | 0,899 | 0,870 | 89 |
| plastic | 0,823 | 0,903 | 0,861 | 72 |
| trash | 0,667 | 0,600 | 0,632 | 20 |

### 7.2 Status terhadap Kriteria Kelayakan (bagian 6)

| Kriteria | Nilai aktual | Lolos |
| :--- | :---: | :---: |
| Akurasi uji ≥ 90% | 85,5% | Tidak |
| Selisih terhadap CNN ≥ 10 poin | +15,3 poin | Ya |
| Macro F1 ≥ 0,89 | 0,827 | Tidak |
| F1 minimum per kelas ≥ 0,75 | 0,632 (trash) | Tidak |
| Latensi CPU rata-rata ≤ 150 ms | 205,8 ms | Tidak |

### 7.3 Temuan dan analisis
- Kelas **trash** paling lemah (F1 0,632) karena datanya paling sedikit (20 citra uji, sekitar 5% dari seluruh data) dan sangat beragam secara visual.
- Pasangan yang paling sering tertukar: **glass ↔ plastic** (botol bening), **cardboard → paper** (8 citra), dan **trash → paper** (4 citra).
- Kurva training menunjukkan akurasi training (~90%) lebih tinggi daripada validasi (~85%), tanda *overfitting* ringan pada data yang relatif kecil (±2.500 citra).
- Dataset berlatar polos, sehingga foto HP di dunia nyata dapat memberi hasil lebih rendah dari angka uji.

### 7.4 Rencana perbaikan
1. Augmentasi data yang lebih kuat (rotasi, flip, zoom, kecerahan/kontras).
2. Tambah data realistis, khususnya kelas `trash` (mis. RealWaste, foto sendiri); petakan ke 6 kelas yang sama.
3. Longgarkan fine-tuning (lebih banyak layer dibuka atau epoch ditambah) dan latih ulang kedua model pada pembagian data yang sama agar perbandingan adil.
4. Tampilkan peringatan "keyakinan rendah" di website saat confidence di bawah 60%.

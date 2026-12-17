> **Catatan:** Proyek ini sekarang memakai **Flask** (lihat `docs/FLASK_APP.md`). Dokumen ini dipertahankan sebagai referensi rancangan awal berbasis Streamlit.

# Spesifikasi Antarmuka & Integrasi OpenCV Streamlit (STREAMLIT_UI_SPEC.md)
## RanVision AI — Panduan Desain UI/UX & Alur Eksekusi Aplikasi Web

**Versi Dokumen:** 1.0.0  
**Framework UI:** Streamlit (`>=1.32.0`) + `streamlit-webrtc` + OpenCV (`cv2`)

---

## 1. Prinsip Desain Antarmuka (UX)

1. **Responsif & Instan:** Model dimuat satu kali menggunakan `@st.cache_resource` sehingga interaksi UI (mengubah slider *Confidence Threshold*, mengaktifkan *Grad-CAM*, berpindah tab) tidak memicu reload model.
2. **Informatif & Edukatif:** Tidak hanya menampilkan teks label Inggris (`plastic`), tetapi menerjemahkannya ke bahasa Indonesia (`Plastik`), jenis pengelolaan (`Anorganik — Daur Ulang`), anjuran warna tempat sampah, dan langkah tindakan nyata.
3. **Jujur terhadap Ketidakpastian:** Prediksi di bawah ambang batas keyakinan (*Confidence Threshold*, default `60%`) diberi penanda visual kuning/peringatan alih-alih mengklaim hasil pasti.

---

## 2. Struktur Navigasi & Tata Letak Halaman

### 2.1 Sidebar (Panel Kontrol Kiri)
- **Header Branding:** Nama proyek **RanVision AI** + subjudul *Klasifikasi Sampah Cerdas (CNN & MobileNetV2)*.
- **Pemilih Sumber Input (`st.radio`):**
  1. `Unggah Gambar (Upload)`
  2. `Ambil Foto Kamera (Snapshot)`
  3. `Live Webcam (OpenCV Real-Time)`
- **Pengaturan Inferensi:**
  - `Confidence Threshold (%)`: `st.slider(min_value=30, max_value=95, value=60, step=5)`
  - `Aktifkan OpenCV CLAHE (Perbaikan Kontras)`: `st.checkbox(value=False)`
  - `Tampilkan Grad-CAM Heatmap`: `st.checkbox(value=True)`
- **Statistik Sesi Aktif:** Metrik ringkas jumlah gambar dipindai dalam sesi berjalan (`st.session_state["history"]`).

### 2.2 Area Utama (4 Tab Terstruktur)

#### Tab 1: Klasifikasi Sampah (Utama)
- **Mode Unggah Gambar:**
  - Mendukung unggahan tunggal atau banyak file (`accept_multiple_files=True`, format `jpg`, `jpeg`, `png`, `webp`).
  - Memperbaiki orientasi EXIF otomatis (`ImageOps.exif_transpose`) sebelum dikonversi ke array OpenCV RGB.
  - Tata letak 2 kolom (`st.columns([1, 1.2])`):
    - **Kolom Kiri (Visual):** Menampilkan gambar asli (dan citra hasil CLAHE jika diaktifkan) berdampingan dengan **Grad-CAM Overlay** (jika toggle aktif).
    - **Kolom Kanan (Analisis & Edukasi):**
      - Kartu hasil prediksi utama: Badge kategori + persentase keyakinan + waktu inferensi (`ms`).
      - Jika `< threshold`: kotak peringatan `st.warning` dengan saran foto ulang lebih dekat/terang.
      - Grafik probabilitas **Top-3 Kelas** menggunakan horizontal bar chart / progress bar berlabel persentase.
      - **Kartu Panduan 3R (`st.expander` / `st.info`):** Warna tong sampah, cara membersihkan/memilah, dan dampak daur ulang.
- **Mode Snapshot Kamera (`st.camera_input`):**
  - Menggunakan kamera browser untuk mengambil 1 foto langsung; alur tampilannya identik dengan mode unggah sehingga pengguna HP maupun laptop dapat langsung mencoba.
- **Mode Live Webcam (`streamlit-webrtc` + OpenCV):**
  - Membuka stream kamera real-time melalui `webrtc_streamer`.
  - Di dalam `VideoTransformerBase.recv(frame)`:
    1. Konversi `frame.to_ndarray(format="bgr24")`.
    2. Jalankan prediksi setiap interval tertentu (misalnya setiap `0.3` detik / throttling) agar FPS tampilan tetap halus.
    3. Gambar kotak label semi-transparan dan teks prediksi (`cv2.rectangle`, `cv2.putText`) langsung pada frame BGR sebelum dikembalikan ke browser.
    4. Jika confidence `< threshold`, tampilkan label `"Tidak Yakin (Arahkan Lebih Dekat)"` berwarna oranye.

#### Tab 2: Evaluasi Model (CNN vs MobileNetV2)
- Menampilkan metrik dari `models/metrics_summary.json` secara dinamis dalam bentuk `st.metric` dan `st.dataframe`:
  - Perbandingan: *Accuracy, Macro Precision, Macro Recall, Macro F1-Score, Jumlah Parameter, Ukuran File (MB), Latensi CPU (ms)*.
- Menampilkan visualisasi grafik dari `models/eval_assets/`:
  - Kurva Training & Validation Accuracy/Loss.
  - Confusion Matrix Baseline CNN vs MobileNetV2.

#### Tab 3: Riwayat Sesi & Ekspor Data
- Menampilkan tabel interaktif (`st.dataframe`) berisi seluruh riwayat klasifikasi selama sesi berjalan (`Timestamp`, `Sumber`, `Nama File`, `Prediksi`, `Confidence (%)`, `Status Threshold`, `Waktu Inferensi (ms)`).
- Tombol **Unduh Riwayat CSV (`st.download_button`)** dan tombol **Bersihkan Riwayat**.

#### Tab 4: Panduan 3R & Tentang Proyek KCB
- Kamus edukasi seluruh 6 (atau 12) jenis sampah lengkap dengan contoh benda dan tips pemilahan di rumah.
- Ringkasan metodologi Kecerdasan Buatan (KCB), arsitektur MobileNetV2, dan kredit sumber dataset Kaggle.

---

## 3. Manajemen Caching & Session State

Untuk menjaga performa dan mencegah kebocoran memori (*memory leak*) pada aplikasi Streamlit:
1. **`@st.cache_resource`:**
   - Memuat model Keras (`tf.keras.models.load_model`) dan dictionary `class_indices.json` + `metrics_summary.json`.
   - Lakukan 1 kali *dummy warm-up inference* (`np.zeros((1, 224, 224, 3))`) saat model pertama kali dimuat agar inferensi pertama pengguna langsung cepat.
2. **`st.session_state`:**
   - `history`: list of dict untuk menyimpan log prediksi sesi.
   - `last_result`: menyimpan output probabilitas terakhir agar penggeseran slider *Confidence Threshold* tidak perlu menghitung ulang `model.predict()`.

---

## 4. Mapping Warna & Badge Kategori Sampah

| Kelas | Warna Badge UI | Ikon | Warna Tong Anjuran |
| :--- | :---: | :---: | :--- |
| `cardboard` | Biru Tua (`#1565C0`) | 📦 | Biru (Kertas & Kardus) |
| `paper` | Biru (`#1E88E5`) | 📄 | Biru (Kertas) |
| `plastic` | Kuning/Amber (`#F9A825`) | 🧴 | Kuning (Plastik & Kemasan) |
| `metal` | Abu Metalik (`#546E7A`) | 🥫 | Kuning (Logam / Kaleng) |
| `glass` | Hijau Tosca (`#00897B`) | 🍾 | Hijau/Khusus Kaca |
| `trash` | Merah/Abu Gelap (`#C62828`) | 🗑️ | Merah / Abu-abu (Residu) |

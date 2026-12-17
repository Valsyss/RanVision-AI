# Product Requirements Document (PRD)
## Sistem Klasifikasi Jenis Sampah Menggunakan Metode Deep Learning Berbasis Computer Vision (RanVision AI)

**Versi Dokumen:** 1.1.0 (antarmuka memakai Flask; status implementasi diperbarui)  
**Status:** Dalam Implementasi — model terlatih dan website Flask berjalan  
**Konteks Proyek:** Proyek Kecerdasan Buatan (KCB) — End-to-End Computer Vision Web Application  
**Teknologi Inti:** Python, Google Colab, TensorFlow + Keras, CNN, MobileNetV2, OpenCV, Kaggle, Flask (HTML/CSS/JS)

---

## 1. Ringkasan Eksekutif

**RanVision AI** adalah sistem aplikasi berbasis web yang memanfaatkan teknologi *Deep Learning* dan *Computer Vision* untuk mengidentifikasi dan mengklasifikasikan jenis sampah secara otomatis dari citra digital (foto maupun aliran kamera *real-time*). Sistem ini dikembangkan menggunakan arsitektur **MobileNetV2** melalui metode *Transfer Learning* dan *Fine-Tuning* yang dibandingkan secara ilmiah dengan arsitektur **Convolutional Neural Network (CNN)** standar sebagai *baseline*.

Produk ini bertujuan menjembatani kesenjangan antara model kecerdasan buatan yang dilatih di lingkungan riset (**Google Colab** dengan dataset **Kaggle**) dan pengguna akhir melalui antarmuka web **Flask** yang ringan, responsif, dan transparan (menampilkan skor keyakinan dan probabilitas tiap kelas; visualisasi **Grad-CAM** menjadi rencana lanjutan), serta edukatif (memberikan panduan pemilahan 3R untuk setiap jenis sampah).

---

## 2. Pernyataan Masalah & Urgensi

### 2.1 Masalah Lapangan
1. **Tingginya Pencampuran Sampah di Sumber:** Masyarakat dan pelaku usaha sering kali ragu atau tidak memiliki pengetahuan yang tepat mengenai kategori sampah tertentu (misalnya membedakan jenis plastik, kemasan berlapis kertas-plastik, atau kaca vs plastik bening), sehingga membuang semuanya ke satu wadah.
2. **Inefisiensi Operasional Bank Sampah & TPS3R:** Petugas pemilahan di bank sampah atau TPS3R masih melakukan penyortiran secara manual yang lambat, melelahkan, dan berisiko terhadap paparan limbah tajam atau kotor.
3. **Kurangnya Umpan Balik Edukatif:** Sistem tempat sampah pintar atau panduan statis konvensional tidak memberikan umpan balik interaktif secara langsung mengenai mengapa suatu benda masuk kategori tertentu dan bagaimana cara menanganinya sebelum dibuang.

### 2.2 Masalah Teknis AI yang Diselesaikan
1. **Variabilitas Visual Citra Sampah:** Objek sampah di dunia nyata memiliki variasi bentuk (terlipat, remuk, pecah), pencahayaan tidak merata, sudut pengambilan gambar beragam, serta latar belakang yang kompleks (*cluttered background*).
2. **Keterbatasan Komputasi Saat Inferensi:** Model *Deep Learning* berparameter sangat besar (seperti ResNet-152 atau VGG-16) terlalu lambat dan berat untuk dijalankan pada komputer standar atau server gratis tanpa GPU saat inferensi web. Oleh karena itu dibutuhkan arsitektur efisien seperti **MobileNetV2**.

---

## 3. Tujuan Produk & Indikator Keberhasilan (KPI)

| Kategori | Objektif | Metrik Kunci (KPI) | Target |
| :--- | :--- | :--- | :--- |
| **Kinerja Model AI** | Klasifikasi akurat dan seimbang di seluruh kelas | Test Accuracy (Data Uji Terpisah) | **≥ 90.0%** |
| **Keseimbangan Kelas** | Tidak ada kelas minoritas yang terabaikan | Macro F1-Score | **≥ 0.89** |
| **Kecepatan Inferensi** | Pengalaman pengguna responsif tanpa jeda panjang | Waktu inferensi per gambar (CPU) | **≤ 150 ms** |
| **Efisiensi Memori** | Mudah di-deploy ke cloud / perangkat lokal | Ukuran file model terlatih (`.keras`/`.h5`) | **≤ 25 MB** |
| **Keandalan Prediksi** | Menghindari klasifikasi paksa pada gambar buram/bukan sampah | Implementasi *Confidence Threshold* | **Ambang 60%** (`Tidak Yakin`) |
| **Transparansi AI** | Pengguna dapat memverifikasi area fokus model | Ketersediaan overlay *Grad-CAM* | **100% prediksi gambar unggahan** |

---

## 4. Target Pengguna & Persona

### Persona 1: Masyarakat Umum / Mahasiswa (Pengguna Edukasi)
- **Profil:** Peduli lingkungan namun sering bingung membedakan jenis sampah daur ulang dan residu.
- **Kebutuhan:** Ingin memfoto sampah lewat ponsel/laptop melalui browser, langsung tahu jenisnya dalam 1–2 detik, serta mendapat panduan singkat apakah harus dicuci, dilipat, atau dibuang ke tempat sampah residu.

### Persona 2: Pengelola Bank Sampah / Petugas Pemilah Pemula
- **Profil:** Operator di Bank Sampah atau lingkungan kampus/sekolah yang melatih relawan baru untuk memilah sampah.
- **Kebutuhan:** Membutuhkan alat bantu visual berbasis kamera laptop/webcam (*real-time*) untuk mempercepat proses penyortiran dan standarisasi kategori sampah.

### Persona 3: Dosen / Penguji / Penilai Akademik Proyek KCB
- **Profil:** Penilai teknis dari mata kuliah Kecerdasan Buatan.
- **Kebutuhan:** Memverifikasi kebenaran metodologi ilmiah (pembagian dataset *train/val/test* tanpa kebocoran, perbandingan objektif CNN *from scratch* vs MobileNetV2, metrik evaluasi lengkap *Confusion Matrix*, kurva pelatihan, dan bukti *Explainable AI* melalui Grad-CAM).

---

## 5. User Stories (Cerita Pengguna)

| ID | Sebagai... | Saya ingin... | Agar... |
| :--- | :--- | :--- | :--- |
| **US-01** | Pengguna Umum | Mengunggah foto sampah berformat JPG/PNG/WEBP melalui aplikasi web | Saya dapat langsung mengetahui kategori sampah beserta tingkat keyakinan model. |
| **US-02** | Pengguna Umum | Melihat 3 prediksi probabilitas teratas (*Top-3 Predictions*) | Saya tetap memperoleh informasi jika objek memiliki kemiripan visual (misal plastik transparan vs kaca). |
| **US-03** | Pengguna Umum | Mendapatkan saran penanganan sampah (cuci/pipihkan/setor/residu) setelah klasifikasi | Saya tahu tindakan nyata yang benar setelah memindai sampah tersebut. |
| **US-04** | Petugas Pemilah | Mengaktifkan mode kamera/webcam secara langsung di browser | Saya dapat memindai beberapa barang sampah berurutan tanpa harus mengambil dan mengunggah file foto satu per satu. |
| **US-05** | Penguji Akademik | Mengaktifkan tampilan heatmap **Grad-CAM** pada hasil prediksi | Saya yakin model benar-benar mengenali fitur objek sampah, bukan latar belakang atau noise. |
| **US-06** | Penguji Akademik | Melihat halaman perbandingan performa **Baseline CNN vs MobileNetV2** beserta grafik evaluasi | Saya dapat menilai peningkatan akurasi dan efisiensi dari metode *Transfer Learning*. |
| **US-07** | Pengembang / Peneliti | Menyimpan riwayat hasil prediksi selama sesi berjalan dan mengekspornya ke CSV | Saya dapat melakukan audit pengujian lapangan dan mencatat tingkat keyakinan model. |

---

## 6. Ruang Lingkup Produk (Scope)

### 6.1 Di Dalam Ruang Lingkup (*In-Scope*)
1. Pipeline pengunduhan dan kurasi dataset citra sampah dari **Kaggle** (6 kelas utama: `cardboard`, `glass`, `metal`, `paper`, `plastic`, `trash`; dengan desain arsitektur fleksibel hingga 12 kelas).
2. Prapemrosesan citra dan augmentasi data berbasis **OpenCV** dan TensorFlow/Keras.
3. Pembangunan, pelatihan, dan komparasi dua pendekatan model di **Google Colab**:
   - Arsitektur **Custom CNN** (dibangun dari awal sebagai *baseline*).
   - Arsitektur **MobileNetV2** (*Transfer Learning* dari bobot ImageNet dilanjutkan *Fine-Tuning*).
4. Evaluasi model lengkap (*Accuracy, Precision, Recall, F1-Score, Confusion Matrix, Loss/Accuracy Curves*) serta visualisasi **Grad-CAM**.
5. Aplikasi web **Flask** dengan fitur unggah gambar, pengambilan foto kamera, pratinjau + konfirmasi sebelum analisis, probabilitas per kelas, edukasi pemilahan 3R, dan halaman informasi performa model. Fitur lanjutan (ambang keyakinan, Grad-CAM di web, CLAHE, riwayat sesi, webcam live) masuk daftar pengembangan berikutnya (lihat tanda status pada bagian 7.2).

### 6.2 Di Luar Ruang Lingkup (*Out-of-Scope*)
1. **Multi-Object Detection (Bounding Box):** Versi 1.0 memfokuskan pada **Image Classification** (satu objek dominan per frame/citra), bukan lokalisasi puluhan objek bertumpuk dengan YOLO/Faster R-CNN.
2. **Integrasi Perangkat Keras IoT / Aktuator Fisik:** Pengendalian servo motor tempat sampah otomatis via Arduino/Raspberry Pi tidak termasuk dalam rilis web aplikasi ini (namun arsitektur model `.tflite` disiapkan agar kompatibel jika dikembangkan pada fase lanjutan).
3. **Autentikasi Pengguna & Database Cloud Permanen:** Aplikasi tidak memerlukan sistem login atau penyimpanan gambar pengguna secara permanen ke database eksternal guna menjaga privasi dan kesederhanaan akses.

---

## 7. Kebutuhan Fungsional (Functional Requirements)

### 7.1 Pipeline Data & Pelatihan (Offline — Google Colab)
- **FR-01 — Akuisisi Dataset Terotomasi:** Sistem pelatihan harus dapat mengunduh dataset sampah dari Kaggle melalui Kaggle API secara reproducible dalam notebook Google Colab.
- **FR-02 — Pembersihan & Pembagian Dataset:** Sistem harus memvalidasi integritas file citra (menghapus gambar rusak/korup dan duplikat identik jika ditemukan) serta melakukan pembagian data secara terstratifikasi (*Stratified Split*): **70% Training, 15% Validation, 15% Testing**.
- **FR-03 — Prapemrosesan Konsisten:** Seluruh citra harus dikonversi ke ruang warna **RGB**, diubah ukurannya ke **224 × 224 piksel**, dan dinormalisasi sesuai kebutuhan model (rescaling `[0, 1]` untuk Custom CNN; `mobilenet_v2.preprocess_input` ke rentang `[-1, 1]` untuk MobileNetV2).
- **FR-04 — Augmentasi Data Terkendali:** Pipeline pelatihan harus menerapkan augmentasi citra (rotasi, pergeseran horizontal/vertikal, zoom, *horizontal flip*, penyesuaian kecerahan) **hanya pada set Training**, guna mencegah *overfitting* tanpa mencemari set Validasi dan Testing.
- **FR-05 — Pelatihan Baseline & Transfer Learning:** Notebook pelatihan harus menyediakan implementasi terstruktur untuk Custom CNN dan MobileNetV2 (2 fase: *Feature Extraction* dengan base frozen + *Fine-Tuning* dengan pembukaan sebagian layer atas dan *learning rate* kecil).
- **FR-06 — Pelatihan Otomatis dengan Callbacks:** Pelatihan harus menggunakan `ModelCheckpoint` (menyimpan bobot `val_accuracy` atau `val_loss` terbaik), `EarlyStopping` (menghentikan pelatihan saat tidak ada peningkatan), dan `ReduceLROnPlateau`.
- **FR-07 — Ekspor Artefak Terstandar:** Pipeline harus mengekspor model terbaik (`.keras` dan opsional `.tflite`), pemetaan label (`class_indices.json`), serta metadata evaluasi (`metrics_summary.json`, grafik confusion matrix & training history).

### 7.2 Aplikasi Inferensi & Antarmuka Pengguna (Online/Lokal — Flask)

> Legenda status: ✅ sudah diimplementasikan · ⏳ sebagian · 🔲 belum (rencana lanjutan).

- **FR-08 — Unggah Citra** ⏳: Pengguna dapat mengunggah satu citra (`JPG`/`PNG`, maks. 10 MB) lewat dropzone (laptop) atau menu "Pilih dari Galeri" (HP), lalu melihat pratinjau pop-up dengan tombol **Ganti Gambar** dan **Analisis**. Unggah batch dan format `WEBP` belum didukung.
- **FR-09 — Input Kamera** ⏳: Pengguna dapat mengambil foto langsung lewat kamera perangkat (`getUserMedia`; wajib HTTPS atau localhost). Klasifikasi *live streaming* 🔲 belum dibuat.
- **FR-10 — Prapemrosesan Opsional Peningkatan Citra (OpenCV)** 🔲: Aplikasi menyediakan opsi prapemrosesan adaptif seperti peningkatan kontras (*CLAHE* pada channel L di ruang warna LAB) atau *center-crop* untuk objek di tengah frame.
- **FR-11 — Output Prediksi & Confidence Threshold** ⏳: Sistem menampilkan kelas terprediksi, persentase keyakinan, dan grafik batang probabilitas **seluruh 6 kelas** ✅. Peringatan "Keyakinan Rendah" saat skor tertinggi `< 60%` 🔲 belum dibuat.
- **FR-12 — Visualisasi Explainable AI (Grad-CAM)** 🔲 (modul `src/gradcam.py` dan gambar contoh sudah ada, belum tersambung ke website): Pengguna dapat mengaktifkan toggle **Tampilkan Grad-CAM Heatmap** untuk melihat peta panas OpenCV (`COLORMAP_JET`) yang dilapiskan (*overlay*) ke citra asli guna menunjukkan bagian objek mana yang paling memengaruhi keputusan MobileNetV2.
- **FR-13 — Rekomendasi Penanganan Sampah (Waste Advisor)** ✅: Setiap prediksi yang valid wajib disertai kartu panduan: kategori besar (Organik / Anorganik Daur Ulang / Residu), warna tempat sampah anjuran, langkah persiapan (mis. cuci, keringkan, pipihkan), dan estimasi nilai daur ulang/edukasi 3R.
- **FR-14 — Dasbor Evaluasi Model** ✅: Halaman "Performa Model" menampilkan metrik aktual MobileNetV2 (akurasi, F1, matriks konfusi 6×6, metrik per kelas, kurva training). Perbandingan langsung dengan Custom CNN belum ditampilkan di web (datanya ada di `metrics_summary.json`).
- **FR-15 — Riwayat Klasifikasi Sesi & Ekspor CSV** 🔲: Aplikasi mencatat riwayat klasifikasi selama sesi aktif (waktu, nama file/sumber, kelas prediksi, skor confidence, status threshold) dan menyediakan tombol unduh log dalam format `.csv`.

---

## 8. Kebutuhan Non-Fungsional (Non-Functional Requirements)

| ID | Kategori | Spesifikasi Kebutuhan |
| :--- | :--- | :--- |
| **NFR-01** | **Performa & Latensi** | Model dimuat satu kali saat server Flask mulai. Target waktu inferensi per gambar di CPU standar ≤ 150 ms (setelah warm-up). Hasil ukur aktual: MobileNetV2 rata-rata ±206 ms di CPU Colab, sehingga target ini belum tercapai. |
| **NFR-02** | **Portabilitas** | Kode inferensi berjalan lintas platform (Windows 10/11, Linux Ubuntu/Debian di server/VPS, macOS) tanpa ketergantungan CUDA GPU saat deployment web. |
| **NFR-03** | **Reproducibility** | Penggunaan random seed tetap (`SEED = 42`) untuk pembagian data NumPy, TensorFlow, dan Python sehingga hasil pelatihan dapat direplikasi. |
| **NFR-04** | **Konsistensi Pipeline** | Fungsi prapemrosesan citra di aplikasi Flask wajib identik 100% dengan fungsi prapemrosesan pada tahap evaluasi di Google Colab (tidak ada perbedaan urutan channel BGR/RGB atau rentang normalisasi). Catatan: model sudah memuat lapisan `Rescaling` sendiri, sehingga server mengirim piksel mentah 0–255. |
| **NFR-05** | **Usabilitas (UX)** | Antarmuka berbahasa Indonesia yang jelas, ramah pengguna non-teknis, mendukung tampilan desktop maupun mobile (*responsive layout*), dengan palet warna bertema lingkungan (*eco-green*). |
| **NFR-06** | **Keamanan & Privasi** | Citra yang diunggah pengguna hanya diproses di memori RAM selama sesi aktif dan tidak disimpan ke penyimpanan permanen maupun dikirim ke pihak ketiga. API key Kaggle tidak boleh pernah masuk ke repositori Git. |
| **NFR-07** | **Ketahanan Error (Reliability)** | Aplikasi harus menangani input citra korup, format tidak didukung, resolusi terlalu kecil/ekstrem, atau akses webcam yang ditolak browser dengan pesan error informatif tanpa menyebabkan crash aplikasi. |

---

## 9. Asumsi, Batasan, dan Risiko

### 9.1 Asumsi
- Dataset Kaggle yang digunakan memiliki pelabelan dasar yang cukup akurat sebagai *ground truth*, meskipun pembersihan minor mungkin diperlukan.
- Pengguna aplikasi web memposisikan satu objek sampah secara cukup jelas dan fokus di dalam frame gambar.
- Pelatihan model memanfaatkan GPU gratis Google Colab (dengan batas durasi sesi ~4–12 jam), sehingga checkpoint berkala disimpan ke Google Drive.

### 9.2 Batasan
- Pencahayaan yang sangat gelap atau objek yang tertutup total oleh bayangan/sampah lain dapat menurunkan skor keyakinan model.
- Kelas `trash` (residu) pada dataset publik sering kali sangat beragam secara visual sehingga berpotensi memiliki *Recall* lebih rendah dibanding kelas spesifik seperti `cardboard` atau `glass`.

### 9.3 Risiko & Mitigasi Singkat
1. **Overfitting pada Dataset Kecil:** Dimitrigasi dengan *Transfer Learning* MobileNetV2, augmentasi data realistik, Dropout (`0.3–0.5`), dan *EarlyStopping*.
2. **Ketidakcocokan Preprocessing Colab vs Web (Bug Klasik BGR vs RGB, double normalization):** Dimitigasi dengan input 0–255 tanpa normalisasi tambahan di server dan memverifikasi hasil prediksi gambar uji yang sama di Colab dan di website.
3. **Kebutuhan RAM TensorFlow saat hosting:** Hosting gratis umumnya hanya 512 MB sehingga tidak cukup. Gunakan VPS/Cloud Run, atau demo lewat Cloudflare Tunnel dari laptop (lihat `docs/DEPLOYMENT.md`).

---

## 10. Kriteria Penerimaan (Acceptance Criteria)

Proyek dinyatakan **Lulus & Siap Dipresentasikan/Dirilis** apabila memenuhi seluruh kriteria berikut:
1. Seluruh notebook pelatihan (EDA, Baseline CNN, MobileNetV2 Transfer Learning & Fine-Tuning) berjalan bersih dari awal hingga akhir tanpa error di Google Colab.
2. Tersedia tabel perbandingan kuantitatif yang jujur dan terukur antara Baseline CNN dan MobileNetV2 pada **Test Set** yang sama.
3. Model utama MobileNetV2 mencapai target akurasi uji **≥ 90%** (atau terdokumentasi jelas analisis penyebab & penanganannya bila dataset memiliki kondisi khusus) dan tersimpan dalam direktori `models/`. **Status aktual:** akurasi uji 85,5% (macro F1 0,827), belum mencapai target; analisis dan rencana perbaikan ada di `docs/EVALUATION.md`.
4. Aplikasi Flask berjalan lancar secara lokal (`python app/app.py`), mendukung upload gambar dan kamera, menampilkan hasil klasifikasi 6 kelas, serta memberikan panduan pemilahan 3R. Grad-CAM di web merupakan fitur lanjutan.
5. Seluruh dokumen proyek (`README.md`, `PRD.md`, `DESIGN.md`, `PLAN.md`, `SKILLS.md`, dan dokumen pendukung `docs/`) lengkap, sinkron dengan implementasi aktual, dan bebas dari kebocoran kredensial.

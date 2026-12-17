# Panduan Deployment & Operasional (DEPLOYMENT.md)
## RanVision AI — Menjalankan Website Flask di Lokal dan Membagikannya

**Versi Dokumen:** 1.1.0 (menggantikan panduan Streamlit)  
**Target Platform:** Windows/Linux/macOS

---

## 1. Menjalankan di Lokal

### 1.1 Prasyarat
- Python 3.10–3.12.
- Artefak model di folder `models/`:
  - `mobilenetv2_waste_best.keras` (hasil training; ±27 MB, wajib untuk hasil asli)
  - `class_indices.json`
  - `metrics_summary.json` (untuk halaman Performa Model)

Tanpa file `.keras`, website tetap berjalan dalam **mode demo** (hasil acak dengan tag "demo").

### 1.2 Langkah di Windows PowerShell
```powershell
cd "f:\RanVision AI"
python -m venv .venv                 # opsional, sekali saja
.\.venv\Scripts\Activate.ps1         # opsional
pip install flask pillow numpy tensorflow
python app/app.py
```
Buka `http://127.0.0.1:5000`. Di terminal harus muncul pesan model dimuat. Untuk berhenti, tekan `Ctrl+C`.

Paket lain di `requirements.txt` (pandas, scikit-learn, opencv, dll.) hanya dibutuhkan notebook dan folder `src/`, bukan website.

### 1.3 Catatan Kamera
Browser hanya mengizinkan kamera pada `http://localhost` atau `https://`. Jika halaman dibuka dari HP lewat alamat LAN (`http://192.168.x.x:5000`), kamera diblokir; gunakan "Pilih dari Galeri" atau tautan HTTPS di bagian 2.

---

## 2. Demo Publik Sementara (Cloudflare Tunnel)

Gratis, tanpa akun, dan tautannya HTTPS (kamera berfungsi di HP). Website tetap berjalan di laptop.

```powershell
winget install --id Cloudflare.cloudflared      # sekali saja, lalu buka ulang terminal
python app/app.py                                # terminal 1
cloudflared tunnel --url http://localhost:5000   # terminal 2
```
Terminal 2 menampilkan alamat `https://xxxx.trycloudflare.com`. Catatan:
- Alamat berubah setiap tunnel dijalankan ulang.
- Aktif hanya selama laptop menyala, online, dan kedua terminal berjalan.
- Jika alamat tidak bisa dibuka, tunggu 30–60 detik, atau ganti DNS ke `1.1.1.1`, atau coba lewat data seluler.

---

## 3. Hosting Permanen

TensorFlow dan model membutuhkan sekitar 1–2 GB RAM, sehingga sebagian besar hosting gratis (512 MB) tidak cukup. Kondisi per akhir 2026 (dapat berubah; cek ulang sebelum memilih):

| Pilihan | Catatan |
| :--- | :--- |
| **VPS** (mis. Hostinger KVM 1, 4 GB RAM, sekitar US$6–12/bulan) | Cocok, tetapi perlu pemasangan sendiri (SSH, Python, `gunicorn`, `nginx`, HTTPS). Hosting biasa (shared) tidak mendukung Flask. |
| **Google Cloud Run** | Bayar sesuai pemakaian; butuh kartu dan Dockerfile. |
| **Hugging Face Spaces** | Docker pada CPU dilaporkan berbayar (PRO) sejak pertengahan 2026. |
| **Render / Railway / Koyeb / PythonAnywhere** (gratis) | RAM 512 MB atau kurang; tidak cukup untuk TensorFlow. |

Jalankan di server dengan:
```bash
gunicorn -w 1 -b 0.0.0.0:8000 app.app:app
```
(satu worker agar model tidak dimuat berulang di memori).

Alternatif untuk host kecil: konversi model ke TFLite dan gunakan runtime TFLite (perlu perubahan `app/app.py`).

---

## 4. Keamanan dan Kebersihan Repositori
- Jangan meng-commit `kaggle.json`, folder `data/`, atau file model besar tanpa Git LFS (lihat `.gitignore`).
- Tautan Cloudflare Tunnel dapat dibuka siapa saja yang memilikinya; jangan disebar ke tempat umum.
- Citra yang diunggah hanya diproses di memori dan tidak disimpan oleh aplikasi.

## 5. Pemeriksaan Sebelum Demo
1. `python app/app.py` menampilkan pesan model dimuat (tidak ada tag "demo" pada hasil).
2. Uji foto nyata dari HP, bukan hanya gambar dari dataset.
3. Uji kamera dari HP lewat tautan HTTPS.
4. Angka di halaman Performa Model cocok dengan `models/metrics_summary.json`.

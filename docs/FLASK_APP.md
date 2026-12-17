# Aplikasi Web Flask — RanVision AI

## Struktur
```
app/
├── app.py              # server Flask
├── templates/index.html
└── static/             # styles.css, script.js, images/
models/
├── mobilenetv2_waste_best.keras   # letakkan hasil training di sini
├── class_indices.json
├── metrics_summary.json
└── eval_assets/
```

## Menjalankan
```powershell
pip install -r requirements.txt
python app/app.py        # buka http://127.0.0.1:5000
```

## Endpoint
| Route | Metode | Fungsi |
| :--- | :--- | :--- |
| `/` | GET | Halaman web |
| `/predict` | POST (field `image`) | JSON: `mode`, `kategori`, `confidence`, `latency_ms`, `rekomendasi`, `probabilitas[]` |
| `/metrics` | GET | Isi metrik MobileNetV2 dari `metrics_summary.json` |

## Catatan teknis penting
- Model memiliki lapisan `Rescaling(1/127.5, offset=-1)` di dalamnya, sehingga server mengirim piksel **0..255** (float32). Jangan menormalisasi lagi.
- Urutan kelas dibaca dari `models/class_indices.json`; label Inggris dipetakan ke tampilan (`trash` -> "Sampah Lainnya").
- Tanpa file model, server berjalan dalam **mode demo** (ditandai "demo" di hasil).

## Deployment
Lihat [DEPLOYMENT.md](DEPLOYMENT.md): demo publik sementara dengan Cloudflare Tunnel dan opsi hosting permanen (VPS / Cloud Run; hosting gratis umumnya kekurangan RAM untuk TensorFlow).

## Belum dibuat (opsional)
Grad-CAM (`src/gradcam.py`), riwayat prediksi, CLAHE, ambang keyakinan 0.60, `src/waste_advisor.py` / `src/inference.py`, dan halaman Panduan untuk 6 kelas.

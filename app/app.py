"""
RanVision AI — server Flask.

Menjalankan website (route "/") dan API klasifikasi (route "/predict").
Jika file model ada di folder models/, prediksi memakai model asli.
Jika belum ada (atau TensorFlow belum terpasang), aplikasi berjalan dalam MODE DEMO.
"""
import hashlib
import io
import json
import os
import time

import numpy as np
from flask import Flask, jsonify, render_template, request
from PIL import Image, ImageOps, UnidentifiedImageError

# ============================================================
# PENGATURAN — sesuaikan dengan model kamu
# ============================================================
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # folder utama proyek
MODEL_DIR = os.path.join(ROOT, "models")
MODEL_PATHS = [os.path.join(MODEL_DIR, "mobilenetv2_waste_best.keras")]   # hasil training notebook 03
IMAGE_SIZE = (224, 224)                      # ukuran input model

# Urutan kelas dibaca dari models/class_indices.json (dibuat notebook training),
# sehingga SELALU sama dengan urutan output model.
# Nama kelas dataset (Inggris) -> nama tampilan di website.
LABEL_MAP = {
    "cardboard": "Kardus",
    "glass": "Kaca",
    "metal": "Logam",
    "paper": "Kertas",
    "plastic": "Plastik",
    "trash": "Sampah Lainnya",
}


def load_class_names():
    path = os.path.join(MODEL_DIR, "class_indices.json")
    try:
        with open(path, encoding="utf-8") as f:
            idx = json.load(f)
        raw = [idx[str(i)] for i in range(len(idx))]
    except (OSError, KeyError, ValueError):
        raw = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
    return [LABEL_MAP.get(n, n) for n in raw]


CLASS_NAMES = load_class_names()

# Model MobileNetV2 kamu SUDAH memiliki lapisan Rescaling(1/127.5, offset=-1)
# di dalamnya, jadi input harus float32 rentang 0..255 (tanpa normalisasi lagi).
# Output sudah softmax.
OUTPUT_IS_PROBABILITY = True

MAX_UPLOAD_MB = 10

# Teks tampilan per kelas
DISPLAY = {
    "Plastik":        ("Plastik (Anorganik)",
                       "Bilas botol, remukkan untuk menghemat ruang, dan masukkan ke tempat sampah daur ulang warna kuning."),
    "Kaca":           ("Kaca (Anorganik)",
                       "Bilas wadah kaca, lepas tutup logam atau plastik, lalu pisahkan dengan hati-hati agar tidak pecah."),
    "Kertas":         ("Kertas (Anorganik)",
                       "Jaga agar tetap kering dan bersih, lalu buang ke tempat sampah kertas warna biru."),
    "Kardus":         ("Kardus (Anorganik)",
                       "Lipat kardus hingga pipih, lepas selotip plastik bila ada, lalu buang ke tempat sampah kertas warna biru."),
    "Logam":          ("Logam & Kaleng (Anorganik)",
                       "Kosongkan dan bilas sisa minuman di dalam kaleng, lalu serahkan ke bank sampah atau tempat sampah daur ulang."),
    "Sampah Lainnya": ("Sampah Lainnya",
                       "Pisahkan dari kemasan plastik, lalu masukkan ke tempat sampah organik warna hijau atau olah menjadi kompos."),
}

# ============================================================
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024

model = None
MODE = "demo"


def load_model():
    """Muat model Keras jika tersedia; kalau tidak, tetap jalan dalam mode demo."""
    global model, MODE
    path = next((p for p in MODEL_PATHS if os.path.exists(p)), None)
    if path is None:
        print("[RanVision] File model tidak ditemukan -> MODE DEMO.")
        return
    try:
        import tensorflow as tf  # impor di sini agar mode demo tidak butuh TensorFlow
        model = tf.keras.models.load_model(path)
        MODE = "model"
        print(f"[RanVision] Model dimuat dari {path}")
    except Exception as exc:  # noqa: BLE001
        print(f"[RanVision] Gagal memuat model ({exc}) -> MODE DEMO.")


def preprocess(img: Image.Image) -> np.ndarray:
    """EXIF fix -> RGB -> resize 224x224 -> float32 [0,255] (normalisasi ada di dalam model)."""
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[-1])
        img = bg
    img = img.convert("RGB").resize(IMAGE_SIZE, Image.BILINEAR)
    return np.expand_dims(np.asarray(img, dtype="float32"), axis=0)


def demo_probabilities(raw: bytes) -> np.ndarray:
    """Probabilitas palsu yang konsisten untuk gambar yang sama (hanya untuk demo UI)."""
    seed = int(hashlib.md5(raw).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    p = rng.dirichlet(np.ones(len(CLASS_NAMES)) * 0.25)
    return p / p.sum()


def softmax(x):
    e = np.exp(x - np.max(x))
    return e / e.sum()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    file = request.files.get("image")
    if file is None or file.filename == "":
        return jsonify(error="Tidak ada gambar yang dikirim."), 400

    raw = file.read()
    try:
        img = Image.open(io.BytesIO(raw))
        img.load()
    except (UnidentifiedImageError, OSError):
        return jsonify(error="File bukan gambar yang valid (gunakan JPG atau PNG)."), 400

    start = time.perf_counter()
    if model is not None:
        out = model.predict(preprocess(img), verbose=0)[0]
        probs = np.asarray(out, dtype="float64")
        if not OUTPUT_IS_PROBABILITY:
            probs = softmax(probs)
    else:
        probs = demo_probabilities(raw)
    latency_ms = round((time.perf_counter() - start) * 1000)

    order = np.argsort(probs)[::-1]
    top = CLASS_NAMES[int(order[0])]
    label, tip = DISPLAY.get(top, (top, ""))

    return jsonify(
        mode=MODE,
        kategori=label,
        confidence=round(float(probs[order[0]]) * 100, 1),
        latency_ms=latency_ms,
        rekomendasi=tip,
        probabilitas=[
            {"kelas": CLASS_NAMES[int(i)], "nilai": round(float(probs[i]) * 100, 1)}
            for i in order
        ],
    )


@app.route("/metrics")
def metrics():
    """Ringkasan metrik evaluasi MobileNetV2 untuk halaman Performa Model."""
    try:
        with open(os.path.join(MODEL_DIR, "metrics_summary.json"), encoding="utf-8") as f:
            return jsonify(json.load(f)["models"]["mobilenetv2"])
    except (OSError, KeyError, ValueError):
        return jsonify(error="metrics_summary.json belum ada."), 404


@app.errorhandler(413)
def too_large(_):
    return jsonify(error=f"Ukuran file melebihi {MAX_UPLOAD_MB} MB."), 413


load_model()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)

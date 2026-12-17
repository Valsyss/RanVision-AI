"""
RanVision AI - Prapemrosesan Citra (Single Source of Truth).

Modul ini dipakai BERSAMA oleh notebook Google Colab dan aplikasi web Flask
agar tidak terjadi training-serving skew (lihat SKILLS.md 2.2).

Konvensi utama
--------------
* Representasi internal citra: ``np.ndarray`` bertipe ``uint8``, bentuk ``(H, W, 3)``,
  urutan channel **RGB**, rentang ``[0, 255]``.
* OpenCV (``cv2.imread`` / ``cv2.VideoCapture``) menghasilkan **BGR** -> wajib
  dikonversi memakai :func:`bgr_to_rgb` atau :func:`load_image_from_cv2`.
* ``PIL.Image.open`` menghasilkan RGB, dan EXIF orientation dikoreksi lewat
  ``PIL.ImageOps.exif_transpose``.
* ``img_size`` selalu ``(tinggi, lebar)`` (sama seperti Keras). ``cv2.resize``
  memakai ``(lebar, tinggi)``; konversinya ditangani di dalam modul ini.

Alur standar::

    rgb  = load_image(source)                        # bytes / PIL / path / frame OpenCV
    rgb  = apply_clahe(rgb)                          # opsional
    rgb  = resize_image(rgb, (224, 224))             # INTER_AREA
    x    = preprocess_for_mobilenetv2(rgb)           # float32 [0, 255] (normalisasi di dalam model)
    x    = to_batch(x)                               # (1, 224, 224, 3)

PERINGATAN double normalization
-------------------------------
Pilih SATU titik normalisasi saja. Lihat docstring
:func:`preprocess_for_cnn` dan :func:`preprocess_for_mobilenetv2`.
"""

from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from PIL import Image, ImageOps

__all__ = [
    "DEFAULT_IMG_SIZE",
    "LETTERBOX_COLOR",
    "load_config",
    "get_project_root",
    "bgr_to_rgb",
    "rgb_to_bgr",
    "load_image",
    "load_image_from_bytes",
    "load_image_from_pil",
    "load_image_from_path",
    "load_image_from_cv2",
    "ensure_rgb",
    "apply_clahe",
    "resize_image",
    "preprocess_image",
    "preprocess_for_cnn",
    "preprocess_for_mobilenetv2",
    "to_batch",
    "sanity_check",
]

DEFAULT_IMG_SIZE: Tuple[int, int] = (224, 224)  # (tinggi, lebar)
LETTERBOX_COLOR: Tuple[int, int, int] = (128, 128, 128)  # abu-abu netral (RGB)

ImageSource = Union[bytes, bytearray, memoryview, io.BytesIO, Image.Image, str, os.PathLike, np.ndarray]


# =============================================================================
# Konfigurasi
# =============================================================================
def get_project_root() -> Path:
    """Kembalikan root proyek (folder yang memuat ``src/``)."""
    return Path(__file__).resolve().parent.parent


def load_config(config_path: Union[str, os.PathLike, None] = None) -> Dict[str, Any]:
    """Baca ``configs/config.yaml`` dan kembalikan sebagai dict.

    ``img_size`` dan ``split_ratio`` dinormalisasi (tuple / dict float). Path relatif
    di dalam ``paths`` / ``model`` dibiarkan relatif terhadap root proyek; gunakan
    ``get_project_root() / cfg["model"]["path"]`` untuk path absolut.

    Parameters
    ----------
    config_path:
        Lokasi file YAML. Default: ``<root_proyek>/configs/config.yaml``.
    """
    import yaml  # impor lokal agar modul tetap ringan bila config tak dipakai

    path = Path(config_path) if config_path else get_project_root() / "configs" / "config.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"File konfigurasi tidak ditemukan: {path}")
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    cfg["img_size"] = tuple(int(v) for v in cfg.get("img_size", DEFAULT_IMG_SIZE))
    if "split_ratio" in cfg:
        cfg["split_ratio"] = {k: float(v) for k, v in cfg["split_ratio"].items()}
        total = sum(cfg["split_ratio"].values())
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"split_ratio harus berjumlah 1.0, ditemukan {total:.4f}")
    return cfg


# =============================================================================
# Konversi ruang warna & format
# =============================================================================
def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    """Konversi eksplisit BGR -> RGB (untuk keluaran OpenCV).

    Mendukung 3-channel (BGR) dan 4-channel (BGRA; alpha dikomposit ke putih).
    Citra grayscale diteruskan ke :func:`ensure_rgb`.
    """
    arr = np.asarray(image)
    if arr.ndim == 2 or (arr.ndim == 3 and arr.shape[2] == 1):
        return ensure_rgb(arr)
    if arr.ndim == 3 and arr.shape[2] == 3:
        return np.ascontiguousarray(cv2.cvtColor(_as_uint8(arr), cv2.COLOR_BGR2RGB))
    if arr.ndim == 3 and arr.shape[2] == 4:
        return _composite_alpha(cv2.cvtColor(_as_uint8(arr), cv2.COLOR_BGRA2RGBA))
    raise ValueError(f"Bentuk citra tidak didukung untuk BGR->RGB: {arr.shape}")


def rgb_to_bgr(image: np.ndarray) -> np.ndarray:
    """Konversi RGB -> BGR (untuk ``cv2.imwrite`` / menggambar overlay OpenCV)."""
    arr = ensure_rgb(image)
    return np.ascontiguousarray(cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))


def _as_uint8(arr: np.ndarray) -> np.ndarray:
    """Pastikan dtype uint8. Float di-clip ke [0, 255]; uint16 diskalakan ke 8-bit."""
    if arr.dtype == np.uint8:
        return arr
    if arr.dtype == np.uint16:
        return (arr >> 8).astype(np.uint8)
    return np.clip(np.rint(arr), 0, 255).astype(np.uint8)


def _composite_alpha(rgba: np.ndarray, background: Tuple[int, int, int] = (255, 255, 255)) -> np.ndarray:
    """Tempelkan citra RGBA ke latar (default putih) -> RGB uint8.

    PNG transparan yang langsung di-drop alpha-nya sering menyisakan latar hitam;
    komposit ke putih lebih mendekati tampilan citra sebenarnya.
    """
    rgba = _as_uint8(rgba)
    alpha = rgba[..., 3:4].astype(np.float32) / 255.0
    bg = np.array(background, dtype=np.float32).reshape(1, 1, 3)
    out = rgba[..., :3].astype(np.float32) * alpha + bg * (1.0 - alpha)
    return np.ascontiguousarray(np.clip(np.rint(out), 0, 255).astype(np.uint8))


def ensure_rgb(image: np.ndarray) -> np.ndarray:
    """Pastikan array berupa ``(H, W, 3)`` uint8 RGB.

    Menangani: grayscale ``(H, W)`` / ``(H, W, 1)``, RGBA ``(H, W, 4)``, serta
    dtype float/uint16. Asumsi: array 3/4-channel SUDAH berurutan RGB. Untuk
    keluaran OpenCV gunakan :func:`bgr_to_rgb` lebih dulu.
    """
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = _as_uint8(arr)
        return np.ascontiguousarray(np.stack([arr] * 3, axis=-1))
    if arr.ndim == 3:
        c = arr.shape[2]
        if c == 1:
            g = _as_uint8(arr[..., 0])
            return np.ascontiguousarray(np.stack([g] * 3, axis=-1))
        if c == 3:
            return np.ascontiguousarray(_as_uint8(arr))
        if c == 4:
            return _composite_alpha(arr)
    raise ValueError(f"Bentuk citra tidak didukung: {arr.shape}")


# =============================================================================
# Loader
# =============================================================================
def load_image_from_pil(img: Image.Image) -> np.ndarray:
    """PIL.Image -> RGB uint8 ``(H, W, 3)`` dengan koreksi EXIF + konversi mode aman.

    Menangani mode ``RGBA``, ``LA``, ``P`` (palet, termasuk transparansi), ``L``,
    ``CMYK``, ``I;16`` dan lainnya.
    """
    img = ImageOps.exif_transpose(img)  # koreksi orientasi foto ponsel
    if img.mode == "P":
        img = img.convert("RGBA") if "transparency" in img.info else img.convert("RGB")
    if img.mode in ("RGBA", "LA", "PA"):
        rgba = np.asarray(img.convert("RGBA"))
        return _composite_alpha(rgba)
    if img.mode in ("I;16", "I;16L", "I;16B", "I"):
        arr = np.asarray(img).astype(np.float32)
        peak = max(float(arr.max()), 1.0)
        img = Image.fromarray(np.clip(arr / peak * 255.0, 0, 255).astype(np.uint8), mode="L")
    if img.mode != "RGB":
        img = img.convert("RGB")
    return np.ascontiguousarray(np.asarray(img, dtype=np.uint8))


def load_image_from_bytes(data: Union[bytes, bytearray, memoryview, io.BytesIO]) -> np.ndarray:
    """Bytes (mis. ``st.file_uploader(...).getvalue()``) -> RGB uint8."""
    buf = data if isinstance(data, io.BytesIO) else io.BytesIO(bytes(data))
    buf.seek(0)
    with Image.open(buf) as img:
        img.load()
        return load_image_from_pil(img)


def load_image_from_path(path: Union[str, os.PathLike]) -> np.ndarray:
    """Path file -> RGB uint8 (lewat PIL agar EXIF & alpha ditangani konsisten)."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"File citra tidak ditemukan: {p}")
    with Image.open(p) as img:
        img.load()
        return load_image_from_pil(img)


def load_image_from_cv2(frame: np.ndarray) -> np.ndarray:
    """Frame OpenCV (BGR / BGRA / gray) -> RGB uint8. Eksplisit mengonversi BGR->RGB."""
    if frame is None:
        raise ValueError("Frame OpenCV bernilai None (cv2.imread gagal / kamera tidak terbaca).")
    return bgr_to_rgb(frame)


def load_image(source: ImageSource, assume_bgr: bool = False) -> np.ndarray:
    """Loader universal -> RGB uint8 ``(H, W, 3)``.

    Parameters
    ----------
    source:
        ``bytes``/``BytesIO`` | ``PIL.Image`` | path (``str``/``Path``) | ``np.ndarray``.
    assume_bgr:
        Hanya untuk ``np.ndarray`` 3/4-channel. ``True`` bila array berasal dari
        OpenCV (BGR) sehingga dikonversi ke RGB. Default ``False`` (array dianggap RGB).
    """
    if isinstance(source, np.ndarray):
        return bgr_to_rgb(source) if assume_bgr else ensure_rgb(source)
    if isinstance(source, Image.Image):
        return load_image_from_pil(source)
    if isinstance(source, (bytes, bytearray, memoryview, io.BytesIO)):
        return load_image_from_bytes(source)
    if isinstance(source, (str, os.PathLike)):
        return load_image_from_path(source)
    raise TypeError(f"Tipe sumber citra tidak didukung: {type(source).__name__}")


# =============================================================================
# Transformasi
# =============================================================================
def apply_clahe(
    rgb_image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """CLAHE (opsional) pada channel ``L`` di ruang warna **CIE LAB**.

    Hanya luminans yang dipertajam sehingga warna (hue/saturasi) tidak bergeser.

    Parameters
    ----------
    rgb_image: citra RGB uint8.
    clip_limit: batas kontras CLAHE.
    tile_grid_size: ukuran grid tile ``(kolom, baris)``.

    Catatan: bila dipakai saat inferensi, CLAHE harus diterapkan juga pada training
    (konsistensi), jika tidak distribusi input akan berbeda.
    """
    rgb = ensure_rgb(rgb_image)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tuple(int(v) for v in tile_grid_size))
    l_eq = clahe.apply(l_ch)
    return np.ascontiguousarray(cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2RGB))


def resize_image(
    rgb_image: np.ndarray,
    img_size: Sequence[int] = DEFAULT_IMG_SIZE,
    preserve_aspect: bool = False,
    pad_color: Tuple[int, int, int] = LETTERBOX_COLOR,
) -> np.ndarray:
    """Resize ke ``img_size`` = ``(tinggi, lebar)`` memakai ``cv2.INTER_AREA``.

    Parameters
    ----------
    preserve_aspect:
        ``False`` (default) -> direct resize (stretch), sejalan dengan pra-latih ImageNet.
        ``True`` -> letterbox: skala mempertahankan rasio aspek, sisa area diisi
        ``pad_color`` (default abu-abu netral ``(128, 128, 128)``), citra di tengah.
        Mode ini harus sama antara training dan inferensi.
    """
    rgb = ensure_rgb(rgb_image)
    target_h, target_w = int(img_size[0]), int(img_size[1])
    h, w = rgb.shape[:2]

    if not preserve_aspect:
        if (h, w) == (target_h, target_w):
            return rgb
        return np.ascontiguousarray(cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_AREA))

    scale = min(target_w / w, target_h / h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.empty((target_h, target_w, 3), dtype=np.uint8)
    canvas[:] = np.array(pad_color, dtype=np.uint8)
    top = (target_h - new_h) // 2
    left = (target_w - new_w) // 2
    canvas[top : top + new_h, left : left + new_w] = resized
    return canvas


def preprocess_image(
    source: ImageSource,
    img_size: Sequence[int] = DEFAULT_IMG_SIZE,
    use_clahe: bool = False,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
    preserve_aspect: bool = False,
    assume_bgr: bool = False,
) -> np.ndarray:
    """Pipeline lengkap sebelum normalisasi: load -> (CLAHE) -> resize.

    Mengembalikan RGB ``uint8`` ``(H, W, 3)`` di rentang ``[0, 255]``. Lanjutkan
    dengan :func:`preprocess_for_cnn` atau :func:`preprocess_for_mobilenetv2`.
    """
    rgb = load_image(source, assume_bgr=assume_bgr)
    if use_clahe:
        rgb = apply_clahe(rgb, clip_limit=clip_limit, tile_grid_size=tile_grid_size)
    return resize_image(rgb, img_size, preserve_aspect=preserve_aspect)


# =============================================================================
# Normalisasi (pisahkan per model untuk mencegah double normalization)
# =============================================================================
def preprocess_for_cnn(rgb_image: np.ndarray) -> np.ndarray:
    """Normalisasi untuk Baseline Custom CNN -> ``float32`` di ``[0.0, 1.0]``.

    PERINGATAN: gunakan fungsi ini HANYA jika model CNN TIDAK memiliki layer
    ``Rescaling(1./255)`` di dalamnya. Jika ``Rescaling`` sudah ada di model
    (seperti pada DESIGN.md), masukkan citra ``[0, 255]`` apa adanya
    (``preprocess_for_mobilenetv2(..., apply_model_preprocess=True)`` atau
    ``rgb.astype("float32")``), bukan keluaran fungsi ini - kalau tidak, terjadi
    double scaling (``/255`` dua kali).
    """
    rgb = ensure_rgb(rgb_image)
    return rgb.astype(np.float32) / 255.0


def preprocess_for_mobilenetv2(rgb_image: np.ndarray, apply_model_preprocess: bool = True) -> np.ndarray:
    """Siapkan input MobileNetV2 -> ``float32``.

    Parameters
    ----------
    apply_model_preprocess:
        Menyatakan bahwa ``mobilenet_v2.preprocess_input`` SUDAH menjadi bagian
        dari model (desain default proyek, lihat DESIGN.md & config
        ``preprocessing.normalization_inside_model: true``).

        * ``True``  (default) -> **tidak** menormalisasi; kembalikan ``float32`` di
          ``[0.0, 255.0]``. Model akan mengubahnya ke ``[-1, 1]`` sendiri.
        * ``False`` -> model TIDAK memiliki preprocess internal, maka fungsi ini
          memanggil ``tf.keras.applications.mobilenet_v2.preprocess_input`` dan
          mengembalikan ``float32`` di ``[-1.0, 1.0]``.

    PERINGATAN: jangan pernah membagi ``255.0`` terlebih dahulu pada jalur MobileNetV2,
    dan jangan menggabungkan ``apply_model_preprocess=False`` dengan model yang sudah
    memuat ``preprocess_input`` (double normalization).
    """
    x = ensure_rgb(rgb_image).astype(np.float32)  # [0, 255]
    if apply_model_preprocess:
        return x
    try:
        from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

        return np.asarray(preprocess_input(x.copy()), dtype=np.float32)
    except ImportError:  # TensorFlow tak terpasang -> rumus identik: x / 127.5 - 1
        return (x / 127.5 - 1.0).astype(np.float32)


def to_batch(x: np.ndarray) -> np.ndarray:
    """Tambahkan dimensi batch: ``(H, W, 3)`` -> ``(1, H, W, 3)``."""
    arr = np.asarray(x)
    if arr.ndim == 3:
        return arr[np.newaxis, ...]
    if arr.ndim == 4:
        return arr
    raise ValueError(f"Diharapkan 3D/4D, ditemukan {arr.shape}")


# =============================================================================
# Sanity check
# =============================================================================
def sanity_check(
    image: Optional[np.ndarray] = None,
    img_size: Sequence[int] = DEFAULT_IMG_SIZE,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Verifikasi shape, dtype dan rentang piksel di setiap tahap pipeline.

    Bila ``image`` tidak diberikan, dipakai citra sintetis (gradien + noise,
    ukuran 480x640 - rasio aspek non-persegi) sehingga tes tidak butuh file.
    Melempar ``AssertionError`` bila ada kontrak yang dilanggar.
    """
    if image is None:
        rng = np.random.default_rng(42)
        yy, xx = np.mgrid[0:480, 0:640]
        base = np.stack([xx / 640.0 * 255, yy / 480.0 * 255, (xx + yy) / 1120.0 * 255], axis=-1)
        image = np.clip(base + rng.normal(0, 10, base.shape), 0, 255).astype(np.uint8)

    h, w = int(img_size[0]), int(img_size[1])
    rgb = preprocess_image(image, img_size)
    rgb_clahe = preprocess_image(image, img_size, use_clahe=True)
    rgb_lb = preprocess_image(image, img_size, preserve_aspect=True)
    cnn = preprocess_for_cnn(rgb)
    mnv2_in = preprocess_for_mobilenetv2(rgb, apply_model_preprocess=True)
    mnv2_out = preprocess_for_mobilenetv2(rgb, apply_model_preprocess=False)

    report = {
        "rgb_uint8": rgb,
        "rgb_clahe": rgb_clahe,
        "rgb_letterbox": rgb_lb,
        "cnn_0_1": cnn,
        "mobilenetv2_inside_model_0_255": mnv2_in,
        "mobilenetv2_outside_model_-1_1": mnv2_out,
    }
    summary: Dict[str, Any] = {}
    for name, arr in report.items():
        summary[name] = {
            "shape": tuple(arr.shape),
            "dtype": str(arr.dtype),
            "min": float(arr.min()),
            "max": float(arr.max()),
        }
        if verbose:
            s = summary[name]
            print(f"{name:34s} shape={s['shape']}  dtype={s['dtype']:8s} min={s['min']:9.4f}  max={s['max']:9.4f}")

    for name in ("rgb_uint8", "rgb_clahe", "rgb_letterbox"):
        assert summary[name]["shape"] == (h, w, 3), f"{name}: shape salah {summary[name]['shape']}"
        assert summary[name]["dtype"] == "uint8", f"{name}: dtype harus uint8"
    assert summary["cnn_0_1"]["dtype"] == "float32" and 0.0 <= summary["cnn_0_1"]["min"] and summary["cnn_0_1"]["max"] <= 1.0
    assert summary["mobilenetv2_inside_model_0_255"]["dtype"] == "float32"
    assert summary["mobilenetv2_inside_model_0_255"]["max"] > 1.0, "Terdeteksi pembagian 255 prematur"
    assert summary["mobilenetv2_inside_model_0_255"]["max"] <= 255.0
    assert -1.0 - 1e-6 <= summary["mobilenetv2_outside_model_-1_1"]["min"]
    assert summary["mobilenetv2_outside_model_-1_1"]["max"] <= 1.0 + 1e-6
    assert summary["mobilenetv2_outside_model_-1_1"]["dtype"] == "float32"
    # Letterbox: sudut atas-kiri pada citra 4:3 -> baris atas berupa padding abu-abu
    assert tuple(int(v) for v in rgb_lb[0, 0]) == LETTERBOX_COLOR, "Letterbox padding tidak abu-abu netral"
    # BGR vs RGB: frame BGR yang dikonversi harus sama dengan array RGB aslinya
    assert np.array_equal(load_image(rgb_to_bgr(rgb), assume_bgr=True), rgb), "Konversi BGR->RGB tidak simetris"
    if verbose:
        print("Sanity check LULUS.")
    return summary


if __name__ == "__main__":
    sanity_check()

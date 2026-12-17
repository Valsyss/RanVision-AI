"""
RanVision AI - Explainable AI (Grad-CAM) & Overlay OpenCV.

Menghitung Gradient-weighted Class Activation Mapping (Grad-CAM) dari layer
konvolusi terakhir backbone MobileNetV2 (``out_relu``) dan melapiskannya sebagai
heatmap OpenCV ``COLORMAP_JET`` di atas citra asli RGB.

Dirancang agar bekerja mulus baik pada model dengan backbone nested
(``mobilenetv2_base``) maupun model datar, di Keras 2 maupun Keras 3.
"""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np
import tensorflow as tf


def _locate_conv_backbone_and_indices(
    model: tf.keras.Model,
    conv_layer_name: str = "out_relu",
) -> Tuple[Optional[int], tf.keras.Model, tf.keras.Model]:
    """Temukan posisi backbone di ``model.layers`` dan bangun sub-model feature extractor."""
    for idx, layer in enumerate(model.layers):
        if isinstance(layer, tf.keras.Model):
            try:
                conv_layer = layer.get_layer(conv_layer_name)
                conv_extractor = tf.keras.Model(
                    inputs=layer.inputs,
                    outputs=[conv_layer.output, layer.output],
                )
                return idx, layer, conv_extractor
            except ValueError:
                continue

    # Fallback jika seluruh layer berada langsung di level atas model
    conv_layer = model.get_layer(conv_layer_name)
    flat_extractor = tf.keras.Model(
        inputs=model.inputs,
        outputs=[conv_layer.output, model.output],
    )
    return None, model, flat_extractor


def make_gradcam_heatmap(
    img_array: np.ndarray,
    model: tf.keras.Model,
    pred_index: Optional[int] = None,
    conv_layer_name: str = "out_relu",
) -> Tuple[np.ndarray, int, float]:
    """Hitung heatmap Grad-CAM bernilai ``[0.0, 1.0]``.

    Parameters
    ----------
    img_array:
        Tensor input berbentuk ``(1, H, W, 3)`` atau ``(H, W, 3)`` pada rentang
        yang diharapkan oleh ``model`` (untuk desain RanVision AI: ``[0, 255]`` float32).
    model:
        Model Keras terlatih.
    pred_index:
        Indeks kelas target. Jika ``None``, otomatis memilih kelas dengan probabilitas tertinggi.
    conv_layer_name:
        Nama layer konvolusi target pada backbone (default ``"out_relu"`` untuk MobileNetV2).

    Returns
    -------
    heatmap : np.ndarray
        Array 2D ``float32`` pada rentang ``[0.0, 1.0]`` (mis. bentuk ``(7, 7)``).
    target_idx : int
        Indeks kelas yang dijelaskan oleh heatmap.
    target_prob : float
        Skor probabilitas kelas tersebut.
    """
    arr = np.asarray(img_array, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[np.newaxis, ...]

    base_idx, _, conv_extractor = _locate_conv_backbone_and_indices(model, conv_layer_name)
    x_tensor = tf.convert_to_tensor(arr, dtype=tf.float32)

    with tf.GradientTape() as tape:
        if base_idx is None:
            conv_outputs, preds = conv_extractor(x_tensor, training=False)
        else:
            # Jalankan layer sebelum backbone (mis. Rescaling)
            x = x_tensor
            for layer in model.layers[:base_idx]:
                if isinstance(layer, tf.keras.layers.InputLayer):
                    continue
                x = layer(x, training=False)

            # Ekstrak peta fitur conv terakhir + output akhir backbone
            conv_outputs, x = conv_extractor(x, training=False)
            tape.watch(conv_outputs)

            # Jalankan sisa kepala klasifikasi (GAP -> BN -> Dropout -> Dense -> Softmax)
            for layer in model.layers[base_idx + 1 :]:
                x = layer(x, training=False)
            preds = x

        if base_idx is None:
            tape.watch(conv_outputs)

        if pred_index is None:
            target_idx = int(tf.argmax(preds[0]))
        else:
            target_idx = int(pred_index)

        class_channel = preds[:, target_idx]

    grads = tape.gradient(class_channel, conv_outputs)
    if grads is None:
        # Fallback aman bila gradien bernilai None
        h, w = int(conv_outputs.shape[1]), int(conv_outputs.shape[2])
        return np.zeros((h, w), dtype=np.float32), target_idx, float(preds[0, target_idx])

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_map = conv_outputs[0]
    heatmap = conv_map @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0.0)
    max_val = tf.reduce_max(heatmap)
    if float(max_val) > 1e-8:
        heatmap = heatmap / max_val

    return heatmap.numpy().astype(np.float32), target_idx, float(preds[0, target_idx])


def overlay_gradcam(
    rgb_image: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.40,
    colormap: int = cv2.COLORMAP_JET,
) -> np.ndarray:
    """Lapiskan heatmap Grad-CAM ke atas citra asli RGB uint8 menggunakan OpenCV.

    Returns
    -------
    np.ndarray
        Citra RGB ``uint8`` berdimensi sama dengan ``rgb_image``.
    """
    img = np.asarray(rgb_image, dtype=np.uint8)
    h, w = img.shape[:2]

    heatmap_resized = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_CUBIC)
    heatmap_uint8 = np.clip(np.rint(heatmap_resized * 255.0), 0, 255).astype(np.uint8)

    colored_bgr = cv2.applyColorMap(heatmap_uint8, colormap)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)

    blended = cv2.addWeighted(img, 1.0 - float(alpha), colored_rgb, float(alpha), 0.0)
    return np.ascontiguousarray(blended)


def generate_gradcam_for_image(
    rgb_uint8: np.ndarray,
    model: tf.keras.Model,
    model_input: np.ndarray,
    pred_index: Optional[int] = None,
    alpha: float = 0.40,
    conv_layer_name: str = "out_relu",
) -> Tuple[np.ndarray, np.ndarray, int, float]:
    """Helper satu pintu: hitung heatmap & langsung hasilkan overlay RGB."""
    heatmap, target_idx, target_prob = make_gradcam_heatmap(
        img_array=model_input,
        model=model,
        pred_index=pred_index,
        conv_layer_name=conv_layer_name,
    )
    overlay = overlay_gradcam(rgb_uint8, heatmap, alpha=alpha)
    return overlay, heatmap, target_idx, target_prob

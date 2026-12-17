"""
RanVision AI - Definisi Arsitektur Model Deep Learning.

Menyediakan arsitektur Baseline Custom CNN dan MobileNetV2 (Transfer Learning +
Fine-Tuning) serta helper augmentasi dan callbacks Keras.

Konvensi input
--------------
Kedua model menyertakan lapisan normalisasi di dalam graf model (sejalan dengan
``configs/config.yaml`` -> ``preprocessing.normalization_inside_model: true``):
- Baseline Custom CNN : ``Rescaling(1./255)``         -> rentang internal [0, 1]
- MobileNetV2         : ``Rescaling(1./127.5, -1.0)`` -> rentang internal [-1, 1]

Dengan demikian, kedua model menerima input ``float32`` pada rentang ``[0, 255]``
tanpa risiko ``Lambda`` deserialization error di Keras 2/3.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple, Union

import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.applications import MobileNetV2


def build_augmentation_layer(seed: int = 42) -> tf.keras.Sequential:
    """Bangun pipeline augmentasi Keras untuk diterapkan HANYA pada set training."""
    return tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal", seed=seed),
            layers.RandomRotation(0.15, seed=seed),
            layers.RandomZoom(0.15, seed=seed),
            layers.RandomTranslation(0.10, 0.10, seed=seed),
            layers.RandomContrast(0.15, seed=seed),
        ],
        name="train_augmentation",
    )


def build_baseline_cnn(
    num_classes: int,
    img_size: Tuple[int, int] = (224, 224),
) -> tf.keras.Model:
    """Bangun arsitektur Baseline Custom CNN 4-blok (from scratch)."""
    inputs = layers.Input(shape=(int(img_size[0]), int(img_size[1]), 3), name="input_rgb")
    x = layers.Rescaling(1.0 / 255.0, name="cnn_rescale_0_1")(inputs)

    for idx, filters in enumerate((32, 64, 128, 256), start=1):
        x = layers.Conv2D(filters, (3, 3), padding="same", activation="relu", name=f"conv_b{idx}")(x)
        x = layers.BatchNormalization(name=f"bn_b{idx}")(x)
        x = layers.MaxPooling2D((2, 2), name=f"pool_b{idx}")(x)

    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(0.4, name="drop_1")(x)
    x = layers.Dense(128, activation="relu", name="fc_128")(x)
    x = layers.Dropout(0.3, name="drop_2")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    return models.Model(inputs=inputs, outputs=outputs, name="Baseline_Custom_CNN")


def build_mobilenetv2(
    num_classes: int,
    img_size: Tuple[int, int] = (224, 224),
    dropout_head: float = 0.35,
    dropout_dense: float = 0.25,
    l2_reg: float = 1e-4,
    weights: Union[str, None] = "imagenet",
) -> tf.keras.Model:
    """Bangun model MobileNetV2 untuk Stage 1 (Feature Extraction, base frozen)."""
    h, w = int(img_size[0]), int(img_size[1])
    inputs = layers.Input(shape=(h, w, 3), name="input_rgb")

    # Ekuivalen persis dengan mobilenet_v2.preprocess_input: x / 127.5 - 1.0
    # Menggunakan Rescaling bawaan agar bebas kendala serialisasi Lambda di Keras 3.
    x = layers.Rescaling(1.0 / 127.5, offset=-1.0, name="mobilenetv2_preprocess")(inputs)

    base_model = MobileNetV2(
        input_shape=(h, w, 3),
        include_top=False,
        weights=weights,
    )
    base_model._name = "mobilenetv2_base"
    base_model.trainable = False

    # training=False menjaga statistik BatchNorm ImageNet tetap stabil
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.BatchNormalization(name="head_bn")(x)
    x = layers.Dropout(dropout_head, name="head_drop_1")(x)
    x = layers.Dense(
        256,
        activation="relu",
        kernel_regularizer=regularizers.l2(l2_reg),
        name="head_fc_256",
    )(x)
    x = layers.Dropout(dropout_dense, name="head_drop_2")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    return models.Model(inputs=inputs, outputs=outputs, name="RanVision_MobileNetV2")


def _find_mobilenet_base(model: tf.keras.Model) -> tf.keras.Model:
    """Cari sub-model backbone MobileNetV2 di dalam model."""
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model) and ("mobilenet" in layer.name.lower()):
            return layer
    raise ValueError("Backbone MobileNetV2 tidak ditemukan di dalam model.")


def unfreeze_top_layers(
    model: tf.keras.Model,
    num_layers_to_unfreeze: int = 40,
    keep_batchnorm_frozen: bool = True,
) -> tf.keras.Model:
    """Buka ``num_layers_to_unfreeze`` layer terakhir MobileNetV2 untuk Stage 2 Fine-Tuning.

    Seluruh layer ``BatchNormalization`` di dalam backbone tetap dibekukan secara
    default agar statistik mean/variance pre-trained ImageNet tidak rusak pada
    batch size sedang.
    """
    base_model = _find_mobilenet_base(model)
    base_model.trainable = True

    total_layers = len(base_model.layers)
    fine_tune_at = max(0, total_layers - int(num_layers_to_unfreeze))

    trainable_count = 0
    for idx, layer in enumerate(base_model.layers):
        if idx < fine_tune_at:
            layer.trainable = False
        elif keep_batchnorm_frozen and isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = True
            trainable_count += 1

    print(
        f"Fine-tuning aktif: membuka {trainable_count} dari {total_layers} layer "
        f"(mulai indeks {fine_tune_at}; BatchNorm frozen={keep_batchnorm_frozen})."
    )
    return model


def get_training_callbacks(
    checkpoint_path: Union[str, Path],
    monitor_ckpt: str = "val_accuracy",
    patience_early_stop: int = 5,
    patience_reduce_lr: int = 2,
    reduce_lr_factor: float = 0.3,
    min_lr: float = 1e-7,
) -> List[tf.keras.callbacks.Callback]:
    """Buat daftar callback standar (ModelCheckpoint, EarlyStopping, ReduceLROnPlateau)."""
    ckpt_path = Path(checkpoint_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    return [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(ckpt_path),
            monitor=monitor_ckpt,
            mode="max" if "acc" in monitor_ckpt else "min",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience_early_stop,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=reduce_lr_factor,
            patience=patience_reduce_lr,
            min_lr=min_lr,
            verbose=1,
        ),
    ]

"""Архитектура CNN, загрузка обученных весов и подготовка изображений к формату 28x28."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from tensorflow import keras
from tensorflow.keras import layers

InvertMode = Literal["auto", "invert", "no_invert"]
FitMode = Literal["smart", "pad", "stretch"]

IMAGE_SIZE = 28
Image.MAX_IMAGE_PIXELS = 25_000_000

CLASSES = [
    {"id": 0, "en": "T-shirt/top", "ru": "Футболка / топ"},
    {"id": 1, "en": "Trouser", "ru": "Брюки"},
    {"id": 2, "en": "Pullover", "ru": "Пуловер / свитер"},
    {"id": 3, "en": "Dress", "ru": "Платье"},
    {"id": 4, "en": "Coat", "ru": "Пальто"},
    {"id": 5, "en": "Sandal", "ru": "Сандалии"},
    {"id": 6, "en": "Shirt", "ru": "Рубашка"},
    {"id": 7, "en": "Sneaker", "ru": "Кроссовки"},
    {"id": 8, "en": "Bag", "ru": "Сумка"},
    {"id": 9, "en": "Ankle boot", "ru": "Ботильоны / ботинки"},
]


@dataclass(frozen=True)
class PreparedImage:
    """Подготовленный тензор 28x28 и параметры предобработки."""

    tensor: np.ndarray
    preview_png_bytes: bytes
    invert_applied: bool
    fit_mode: FitMode
    original_size: tuple[int, int]


def build_cnn() -> keras.Model:
    """Та же архитектура CNN, что использовалась при обучении в тетрадке."""
    return keras.Sequential(
        [
            layers.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 1)),
            layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
            layers.MaxPooling2D((2, 2), strides=2),
            layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
            layers.MaxPooling2D((2, 2), strides=2),
            layers.Dropout(0.25),
            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.30),
            layers.Dense(10, activation="softmax"),
        ],
        name="fashion_cnn",
    )


def load_trained_model(weights_path: Path) -> keras.Model:
    """Создать сеть, загрузить готовые веса и выполнить прогревочный прогон."""
    if not weights_path.is_file():
        raise FileNotFoundError(
            f"Файл весов не найден: {weights_path}. Сначала выполните обучение в train_fashion_mnist.ipynb."
        )
    model = build_cnn()
    model.load_weights(weights_path)
    model(np.zeros((1, IMAGE_SIZE, IMAGE_SIZE, 1), dtype=np.float32), training=False)
    return model


def _to_grayscale(img: Image.Image, invert_mode: InvertMode) -> Image.Image:
    """Перевести фото в оттенки серого, аккуратно убрав прозрачный фон."""
    has_alpha = img.mode in ("RGBA", "LA", "PA") or (
        img.mode == "P" and "transparency" in img.info
    )
    if not has_alpha:
        return img.convert("L")

    rgba = img.convert("RGBA")
    alpha = np.asarray(rgba.getchannel("A"))
    if not (alpha < 245).any():
        return rgba.convert("L")

    rgb_gray = np.asarray(rgba.convert("RGB").convert("L"), dtype=np.float32)
    opaque = alpha >= 128

    if invert_mode == "invert":
        bg_color = (255, 255, 255)
    elif invert_mode == "no_invert":
        bg_color = (0, 0, 0)
    elif opaque.any() and float(np.median(rgb_gray[opaque])) > 170.0:
        bg_color = (0, 0, 0)
    else:
        bg_color = (255, 255, 255)

    background = Image.new("RGBA", rgba.size, (*bg_color, 255))
    return Image.alpha_composite(background, rgba).convert("L")


def _border_median(arr: np.ndarray) -> float:
    """Определить среднюю яркость краёв изображения (цвет фона)."""
    h, w = arr.shape
    t = max(1, min(6, min(h, w) // 14))
    edges = np.concatenate(
        [arr[:t, :].ravel(), arr[-t:, :].ravel(), arr[:, :t].ravel(), arr[:, -t:].ravel()]
    )
    return float(np.median(edges))


def prepare_image(
    raw_bytes: bytes,
    *,
    invert_mode: InvertMode = "auto",
    fit_mode: FitMode = "smart",
) -> PreparedImage:
    """Преобразовать загруженный файл в тензор [1, 28, 28, 1] в диапазоне [0, 1]."""
    if not raw_bytes:
        raise ValueError("Получен пустой файл изображения.")

    try:
        with Image.open(io.BytesIO(raw_bytes)) as opened:
            opened.load()
            img = ImageOps.exif_transpose(opened)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Файл не является корректным изображением.") from exc

    original_size = (img.width, img.height)
    gray = _to_grayscale(img, invert_mode)
    pixels = np.asarray(gray, dtype=np.float32)

    border_val = _border_median(pixels)
    if invert_mode == "invert":
        invert_applied = True
    elif invert_mode == "no_invert":
        invert_applied = False
    else:
        invert_applied = border_val > 127.5

    if invert_applied:
        pixels = 255.0 - pixels

    if fit_mode == "stretch":
        work_img = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8), mode="L")
        final_img = work_img.resize((IMAGE_SIZE, IMAGE_SIZE), resample=Image.Resampling.LANCZOS)
    elif original_size == (IMAGE_SIZE, IMAGE_SIZE):
        final_img = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8), mode="L")
    elif fit_mode == "pad":
        bg_after = int(round(_border_median(pixels)))
        work_img = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8), mode="L")
        final_img = ImageOps.pad(
            work_img,
            (IMAGE_SIZE, IMAGE_SIZE),
            method=Image.Resampling.LANCZOS,
            color=bg_after,
        )
    else:
        bg_floor = _border_median(pixels)
        if 0.0 < bg_floor < 60.0:
            pixels = np.clip((pixels - bg_floor) * (255.0 / max(1.0, 255.0 - bg_floor)), 0.0, 255.0)

        work_img = Image.fromarray(pixels.astype(np.uint8), mode="L")
        bbox = work_img.point(lambda p: 255 if p > 22 else 0).getbbox()
        if bbox:
            work_img = work_img.crop(bbox)

        padded_inner = ImageOps.pad(
            work_img,
            (24, 24),
            method=Image.Resampling.LANCZOS,
            color=0,
        )
        final_img = ImageOps.expand(padded_inner, border=2, fill=0)

    final_arr = np.asarray(final_img, dtype=np.float32)
    tensor = (final_arr / 255.0)[None, ..., None]

    preview_buf = io.BytesIO()
    final_img.save(preview_buf, format="PNG")

    return PreparedImage(
        tensor=tensor,
        preview_png_bytes=preview_buf.getvalue(),
        invert_applied=invert_applied,
        fit_mode=fit_mode,
        original_size=original_size,
    )

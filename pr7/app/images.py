"""Підготовка зображення до надсилання моделі.

Файл від користувача — недовірені байти: розширення нічого не гарантує, це
може бути не зображення, пошкоджений файл, картинка на 40 мегапікселів чи
фото, повернуте на бік (орієнтація записана в EXIF, а не в пікселях).
Модуль вирішує, що можна віддати моделі й у якому вигляді. Про модель він
не знає: повертає підготовлені байти, data URL і відомості про них; як
вкласти їх у запит — справа `app/llm.py`.

Рішення:

* **Перевірка байтів, а не імені:** порожній файл, завеликий файл, не
  зображення, формат поза PNG/JPEG/WEBP, пошкоджений (не декодується
  повністю) — `ImageError` із `kind` і поясненням для користувача.
* **Запобіжник пікселів:** `Image.MAX_IMAGE_PIXELS` задано з конфігурації, а
  розмір перевіряється за заголовком ДО декодування — файл на 40 Мпікс не
  розгортається в памʼяті.
* **Мінімальна роздільність:** знімок, менший за `MIN_IMAGE_SHORT_SIDE` ×
  `MIN_IMAGE_LONG_SIDE` (за замовчуванням 320 × 420, тож 300 × 400
  відсікається, а 396 × 561 — ні), не віддається моделі: цифри на ньому не
  розібрати, а модель їх не розпізнає, а вигадає. Користувача просять
  перезняти. Межу варто перевірити на зразках (`eval/`), а не приймати на віру.
* **EXIF:** `ImageOps.exif_transpose` — модель отримує пікселі, повернуті так,
  як їх бачить людина.
* **Розмір:** за довшою стороною до `MAX_IMAGE_SIDE` із збереженням
  пропорцій, без збільшення. Ціна зображення в токенах росте з роздільністю,
  а дрібний шрифт зі зменшенням зливається — компроміс вимірюється в `eval/`.
* **Формат:** `IMAGE_FORMAT` = PNG (без втрат, довкола цифр немає
  артефактів, файл більший) або JPEG (`IMAGE_JPEG_QUALITY`). Прозорість
  заливається білим, режим — RGB.
* **Різкість** (`sharpness`) лише вимірюється й повертається: вона допомагає
  знайти межу «перезніміть», але рішення на ній без перевірки не будується.
  Поріг `MIN_SHARPNESS` вимкнено (0), доки ви не виміряєте його на зразках.
"""

import base64
import io
import os
import time
from dataclasses import dataclass, field

from dotenv import load_dotenv
from PIL import Image, ImageFilter, ImageOps, ImageStat, UnidentifiedImageError

load_dotenv()


def _env(*names: str, default: str) -> str:
    for name in names:
        value = os.getenv(name, "").strip()
        if value:
            return value
    return default


# Конфігурація. Старі назви з каркаса (UPLOAD_MAX_MB, IMAGE_MAX_SIDE) теж приймаються.
MAX_FILE_SIZE_MB = float(_env("MAX_FILE_SIZE_MB", "UPLOAD_MAX_MB", default="10"))
MAX_FILE_BYTES = int(MAX_FILE_SIZE_MB * 1024 * 1024)
MAX_IMAGE_SIDE = int(_env("MAX_IMAGE_SIDE", "IMAGE_MAX_SIDE", default="1600"))
MAX_IMAGE_PIXELS = int(_env("MAX_IMAGE_PIXELS", default="40000000"))
MIN_IMAGE_SHORT_SIDE = int(_env("MIN_IMAGE_SHORT_SIDE", default="320"))
MIN_IMAGE_LONG_SIDE = int(_env("MIN_IMAGE_LONG_SIDE", default="420"))
IMAGE_FORMAT = _env("IMAGE_FORMAT", default="PNG").upper()
IMAGE_JPEG_QUALITY = int(_env("IMAGE_JPEG_QUALITY", default="90"))
MIN_SHARPNESS = float(_env("MIN_SHARPNESS", default="0"))

ALLOWED_FORMATS = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp"}
OUTPUT_FORMATS = ("PNG", "JPEG")

# Запобіжник Pillow від «бомб розпакування»: понад ліміт — попередження, понад
# подвійний ліміт — виняток. Свою жорстку перевірку робимо за заголовком.
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS


class ImageError(Exception):
    """Файл не можна віддати моделі. Повідомлення — для користувача.

    `kind`: `empty`, `too_large`, `not_image`, `unsupported`, `corrupt`,
    `too_many_pixels`, `too_small`, `too_blurry`, `bad_config`.
    """

    def __init__(self, message: str, kind: str = "not_image"):
        super().__init__(message)
        self.message = message
        self.kind = kind


@dataclass
class PreparedImage:
    """Зображення, готове до надсилання.

    `data` і `mime` — те, що піде моделі; `data_url` — те саме як
    `data:<mime>;base64,…`. `original` і `sent` — розміри до й після
    підготовки: `{"width", "height", "bytes", "format"}` (для `original`
    додатково `exif_orientation`, для `sent` — `sharpness`). `prep_time` —
    секунди, витрачені на підготовку.
    """

    data: bytes
    mime: str
    original: dict
    sent: dict
    prep_time: float = 0.0
    notes: list[str] = field(default_factory=list)

    @property
    def data_url(self) -> str:
        return f"data:{self.mime};base64,{base64.b64encode(self.data).decode('ascii')}"


def sharpness(img: Image.Image, width: int = 800) -> float:
    """Оцінка різкості: розкид яскравості після виділення країв.

    Чим різкіший знімок, тим більший розкид; розмитий дає малий. Міряється на
    копії фіксованої ширини, щоб числа були порівнянні між знімками різного
    розміру. Це оцінка, а не вердикт: різний вміст дає різний базовий рівень.
    """
    gray = img.convert("L")
    if gray.width != width:
        gray = gray.resize((width, max(1, round(gray.height * width / gray.width))), Image.Resampling.BILINEAR)
    edges = gray.filter(ImageFilter.FIND_EDGES)
    return float(ImageStat.Stat(edges).stddev[0])


def _flatten(img: Image.Image) -> Image.Image:
    """Привести до RGB; прозорість заливається білим (інакше JPEG дасть чорне тло)."""
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.getchannel("A"))
        return background
    if img.mode != "RGB":
        return img.convert("RGB")
    return img


def prepare(
    content: bytes,
    *,
    max_side: int | None = None,
    fmt: str | None = None,
    jpeg_quality: int | None = None,
) -> PreparedImage:
    """Перевірити байти, що надійшли, і підготувати зображення для моделі.

    `max_side`, `fmt`, `jpeg_quality` перевизначають конфігурацію (для
    експериментів `eval/`). Непридатний файл — `ImageError`.
    """
    started = time.perf_counter()
    side = MAX_IMAGE_SIDE if max_side is None else max_side
    out_fmt = (fmt or IMAGE_FORMAT).upper()
    quality = IMAGE_JPEG_QUALITY if jpeg_quality is None else jpeg_quality
    if out_fmt not in OUTPUT_FORMATS or side < 64 or not 1 <= quality <= 100:
        raise ImageError("Некоректна конфігурація підготовки зображення.", "bad_config")

    if not content:
        raise ImageError("Файл порожній.", "empty")
    if len(content) > MAX_FILE_BYTES:
        raise ImageError(f"Файл завеликий: {len(content) / 1024 / 1024:.1f} МБ, дозволено до "
                         f"{MAX_FILE_SIZE_MB:g} МБ.", "too_large")

    try:
        img = Image.open(io.BytesIO(content))
        src_format = img.format
        raw_w, raw_h = img.size                      # за заголовком, без декодування
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError, SyntaxError):
        raise ImageError("Це не зображення: файл не вдалося розпізнати. Надішліть PNG, JPEG або WEBP.",
                         "not_image") from None
    if src_format not in ALLOWED_FORMATS:
        raise ImageError(f"Формат {src_format} не підтримується. Надішліть PNG, JPEG або WEBP.", "unsupported")
    if raw_w * raw_h > MAX_IMAGE_PIXELS:
        raise ImageError(f"Зображення завелике: {raw_w}×{raw_h} пікселів (дозволено до "
                         f"{MAX_IMAGE_PIXELS / 1e6:.0f} Мпікс).", "too_many_pixels")

    try:
        img.load()                                   # повне декодування: ловить обрізані й биті файли
        exif_orientation = img.getexif().get(0x0112, 1)
        oriented = ImageOps.exif_transpose(img)
        oriented = _flatten(oriented)
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError, MemoryError):
        raise ImageError("Файл пошкоджений: зображення не вдалося прочитати повністю. "
                         "Спробуйте зберегти чи зняти документ ще раз.", "corrupt") from None

    width, height = oriented.size
    if min(width, height) < MIN_IMAGE_SHORT_SIDE or max(width, height) < MIN_IMAGE_LONG_SIDE:
        raise ImageError(f"Знімок замалий: {width}×{height}, потрібно щонайменше "
                         f"{MIN_IMAGE_SHORT_SIDE}×{MIN_IMAGE_LONG_SIDE}. Перезніміть документ ближче "
                         "або з вищою роздільністю — цифри на такому знімку не розібрати.", "too_small")

    notes: list[str] = []
    if exif_orientation not in (1, None):
        notes.append(f"орієнтацію виправлено за EXIF (тег {exif_orientation})")

    sharp = sharpness(oriented)
    if MIN_SHARPNESS and sharp < MIN_SHARPNESS:
        raise ImageError(f"Знімок надто нечіткий (різкість {sharp:.1f} < {MIN_SHARPNESS:g}). "
                         "Перезніміть документ.", "too_blurry")

    if max(width, height) > side:
        scale = side / max(width, height)
        oriented = oriented.resize((max(1, round(width * scale)), max(1, round(height * scale))),
                                   Image.Resampling.LANCZOS)
        notes.append(f"зменшено до {oriented.width}×{oriented.height}")

    buffer = io.BytesIO()
    if out_fmt == "PNG":
        oriented.save(buffer, "PNG", compress_level=6)   # optimize=True дає -9% розміру ціною ×10 часу
    else:
        oriented.save(buffer, "JPEG", quality=quality, optimize=True)
    data = buffer.getvalue()

    return PreparedImage(
        data=data,
        mime=ALLOWED_FORMATS[out_fmt],
        original={"width": raw_w, "height": raw_h, "bytes": len(content), "format": src_format,
                  "exif_orientation": int(exif_orientation or 1)},
        sent={"width": oriented.width, "height": oriented.height, "bytes": len(data), "format": out_fmt,
              "sharpness": round(sharp, 2)},
        prep_time=time.perf_counter() - started,
        notes=notes,
    )

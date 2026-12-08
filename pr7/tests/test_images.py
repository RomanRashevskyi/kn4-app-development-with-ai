import base64
import io
import unittest

from PIL import Image

from tests import helpers  # noqa: F401
from app import images


def png(w=900, h=1300, color="white", mode="RGB"):
    buf = io.BytesIO()
    Image.new(mode, (w, h), color).save(buf, "PNG")
    return buf.getvalue()


def text_image(w=900, h=1300):
    im = Image.new("RGB", (w, h), "white")
    for y in range(0, h, 20):
        for x in range(0, w, 40):
            im.paste((0, 0, 0), (x, y, x + 15, y + 6))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


class PrepareTests(unittest.TestCase):
    def test_rejects_empty_garbage_and_wrong_kind(self):
        with self.assertRaises(images.ImageError) as cm:
            images.prepare(b"")
        self.assertEqual(cm.exception.kind, "empty")
        with self.assertRaises(images.ImageError) as cm:
            images.prepare(b"%PDF-1.4 not an image at all")
        self.assertEqual(cm.exception.kind, "not_image")
        with self.assertRaises(images.ImageError) as cm:
            images.prepare("це текст.png".encode())
        self.assertEqual(cm.exception.kind, "not_image")

    def test_rejects_unsupported_format(self):
        buf = io.BytesIO()
        Image.new("RGB", (800, 1000), "white").save(buf, "BMP")
        with self.assertRaises(images.ImageError) as cm:
            images.prepare(buf.getvalue())
        self.assertEqual(cm.exception.kind, "unsupported")

    def test_rejects_truncated_file(self):
        data = text_image()
        with self.assertRaises(images.ImageError) as cm:
            images.prepare(data[: len(data) // 2])
        self.assertIn(cm.exception.kind, ("corrupt", "not_image"))

    def test_rejects_corrupted_body(self):
        data = bytearray(text_image())
        for i in range(200, 400):
            data[i] = 0xFF
        with self.assertRaises(images.ImageError):
            images.prepare(bytes(data))

    def test_rejects_oversized_file(self):
        old = images.MAX_FILE_BYTES
        images.MAX_FILE_BYTES = 1000
        try:
            with self.assertRaises(images.ImageError) as cm:
                images.prepare(png())
            self.assertEqual(cm.exception.kind, "too_large")
            self.assertIn("МБ", cm.exception.message)
        finally:
            images.MAX_FILE_BYTES = old

    def test_rejects_too_many_pixels_before_decoding(self):
        old = images.MAX_IMAGE_PIXELS
        images.MAX_IMAGE_PIXELS = 500_000
        try:
            with self.assertRaises(images.ImageError) as cm:
                images.prepare(png(1000, 1000))
            self.assertEqual(cm.exception.kind, "too_many_pixels")
        finally:
            images.MAX_IMAGE_PIXELS = old

    def test_pillow_bomb_guard_is_configured(self):
        self.assertEqual(Image.MAX_IMAGE_PIXELS, images.MAX_IMAGE_PIXELS)

    def test_rejects_too_small(self):
        with self.assertRaises(images.ImageError) as cm:
            images.prepare(png(300, 400))
        self.assertEqual(cm.exception.kind, "too_small")
        self.assertIn("Перезніміть", cm.exception.message)
        images.prepare(png(396, 561))                  # розмір «lowres» із зразків — проходить

    def test_downscale_keeps_aspect_and_never_upscales(self):
        p = images.prepare(png(1240, 1754), max_side=800)
        self.assertEqual(max(p.sent["width"], p.sent["height"]), 800)
        self.assertAlmostEqual(p.sent["width"] / p.sent["height"], 1240 / 1754, places=2)
        self.assertEqual((p.original["width"], p.original["height"]), (1240, 1754))
        small = images.prepare(png(700, 900), max_side=1600)
        self.assertEqual((small.sent["width"], small.sent["height"]), (700, 900))

    def test_exif_orientation_applied(self):
        im = Image.new("RGB", (800, 1200), "white")
        exif = Image.Exif()
        exif[0x0112] = 6                                # потрібно повернути на 90°
        buf = io.BytesIO()
        im.save(buf, "JPEG", exif=exif)
        p = images.prepare(buf.getvalue(), max_side=2000)
        self.assertEqual((p.sent["width"], p.sent["height"]), (1200, 800))
        self.assertEqual(p.original["exif_orientation"], 6)
        self.assertTrue(any("EXIF" in n for n in p.notes))

    def test_output_format_and_data_url(self):
        p = images.prepare(png(), fmt="PNG")
        self.assertEqual(p.mime, "image/png")
        self.assertTrue(p.data_url.startswith("data:image/png;base64,"))
        self.assertEqual(base64.b64decode(p.data_url.split(",", 1)[1]), p.data)
        j = images.prepare(text_image(), fmt="JPEG")
        self.assertEqual(j.mime, "image/jpeg")
        self.assertEqual(Image.open(io.BytesIO(j.data)).format, "JPEG")

    def test_alpha_flattened_to_white(self):
        buf = io.BytesIO()
        Image.new("RGBA", (800, 1000), (0, 0, 0, 0)).save(buf, "PNG")
        p = images.prepare(buf.getvalue(), fmt="JPEG")
        self.assertEqual(Image.open(io.BytesIO(p.data)).convert("RGB").getpixel((10, 10)), (255, 255, 255))

    def test_metadata_and_time(self):
        p = images.prepare(png())
        for key in ("width", "height", "bytes", "format"):
            self.assertIn(key, p.original)
            self.assertIn(key, p.sent)
        self.assertGreater(p.prep_time, 0)

    def test_bad_config(self):
        with self.assertRaises(images.ImageError) as cm:
            images.prepare(png(), fmt="GIF")
        self.assertEqual(cm.exception.kind, "bad_config")

    def test_sharpness_orders_blur(self):
        from PIL import ImageFilter
        sharp = Image.open(io.BytesIO(text_image()))
        blurred = sharp.filter(ImageFilter.GaussianBlur(3))
        self.assertGreater(images.sharpness(sharp), images.sharpness(blurred))


if __name__ == "__main__":
    unittest.main()

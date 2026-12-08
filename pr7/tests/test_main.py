import io
import unittest

from PIL import Image

from tests import helpers

try:
    from fastapi.testclient import TestClient
except Exception:  # fastapi/httpx не встановлено
    TestClient = None

from app import extraction, llm  # noqa: E402

EXP = helpers.load_expected()


def png_bytes(w=900, h=1300):
    buf = io.BytesIO()
    Image.new("RGB", (w, h), "white").save(buf, "PNG")
    return buf.getvalue()


@unittest.skipIf(TestClient is None, "потрібні fastapi та httpx")
class WebTests(unittest.TestCase):
    def setUp(self):
        from app import main
        self.main = main
        self.client = TestClient(main.app)
        self._extract = llm.extract

    def tearDown(self):
        llm.extract = self._extract

    def post(self, content, name="a.png", ctype="image/png"):
        return self.client.post("/api/extract", files={"image": (name, content, ctype)})

    def test_pages_and_status(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertIn("llm_configured", self.client.get("/api/status").json())
        groups = self.client.get("/api/samples").json()
        self.assertIn("clean", groups)

    def test_bad_files_give_4xx_not_500(self):
        self.assertEqual(self.post(b"").status_code, 422)
        r = self.post("це не картинка".encode(), "a.png")
        self.assertEqual(r.status_code, 422)
        self.assertIsInstance(r.json()["detail"], str)
        self.assertEqual(self.post(png_bytes(300, 400)).status_code, 422)
        r = self.client.post("/api/extract", data={"x": "y"})
        self.assertEqual(r.status_code, 422)
        self.assertIsInstance(r.json()["detail"], str)

    def test_oversized_upload_is_413(self):
        from app import images
        old = images.MAX_FILE_BYTES
        images.MAX_FILE_BYTES = 1000
        try:
            self.assertEqual(self.post(png_bytes()).status_code, 413)
        finally:
            images.MAX_FILE_BYTES = old

    def test_model_failures_mapped(self):
        for kind, status in (("timeout", 504), ("rate_limit", 429), ("auth", 503), ("invalid_response", 502), ("refused", 422)):
            def boom(image, kind=kind):
                raise llm.LLMError(kind, "x", retry_after=7 if kind == "rate_limit" else None)
            llm.extract = boom
            r = self.post(png_bytes())
            self.assertEqual(r.status_code, status, kind)
            self.assertIsInstance(r.json()["detail"], str)
            if kind == "rate_limit":
                self.assertEqual(r.headers.get("retry-after"), "7")

    def test_success_payload_has_strings_for_money_and_page_fields(self):
        key = "clean/rahunok-05.png"
        llm.extract = lambda image: helpers.oracle(EXP[key]["fields"])(image)
        r = self.post((helpers.SAMPLES / key).read_bytes(), "rahunok-05.png")
        self.assertEqual(r.status_code, 200)
        d = r.json()
        self.assertEqual(d["decision"], "review")
        self.assertIsInstance(d["document"]["total_amount"], str)
        self.assertEqual(d["document"]["items"][1]["total"], "12570.00")
        self.assertIn("arithmetic_line", {i["rule"] for i in d["issues"]})
        self.assertEqual(set(d["elapsed"]), {"prep_time", "llm_time", "rules_time"})
        self.assertIn("prompt_tokens", d["usage"])
        self.assertIn("original", d["image"])


if __name__ == "__main__":
    unittest.main()

import io
import os
import sys
import unittest

from PIL import Image

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from app import app


def make_image_file(value=170):
    img = Image.new("RGB", (128, 128), (value, value, value))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    buf.seek(0)
    return buf


class ApiTests(unittest.TestCase):
    def setUp(self):
        app.config["TESTING"] = True
        self.client = app.test_client()

    def test_health(self):
        res = self.client.get("/api/health")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data["status"], "ok")
        self.assertIn("version", data)

    def test_analyze_missing_file(self):
        res = self.client.post("/api/analyze", data={})
        self.assertEqual(res.status_code, 400)
        self.assertEqual(res.get_json()["status"], "error")

    def test_analyze_invalid_extension(self):
        data = {"image": (io.BytesIO(b"fake"), "image.txt")}
        res = self.client.post("/api/analyze", content_type="multipart/form-data", data=data)
        self.assertEqual(res.status_code, 400)
        self.assertEqual(res.get_json()["status"], "error")

    def test_analyze_success(self):
        data = {"image": (make_image_file(), "sample.jpg")}
        res = self.client.post("/api/analyze", content_type="multipart/form-data", data=data)
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()
        self.assertEqual(payload["status"], "ok")
        self.assertIn("prediction", payload)
        self.assertIn("nutrition", payload)
        self.assertIn("oil_analysis", payload)
        self.assertIn("health_classification", payload)
        self.assertIn("portion_recommendation", payload)
        self.assertIn("meta", payload)

    def test_benchmark_endpoint(self):
        res = self.client.get("/api/benchmark/latest")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data["status"], "ok")
        self.assertIn("benchmark", data)


if __name__ == "__main__":
    unittest.main()

"""
NutriVision Flask API server.
"""

from __future__ import annotations

from flask import Flask, jsonify, request
from flask_cors import CORS

from benchmark import get_latest_benchmark_summary
from config import API_VERSION, DISCLAIMER, ensure_runtime_dirs, set_global_determinism
from nutrition_db import get_all_foods
from pipeline import NutritionPipeline

app = Flask(__name__)
CORS(app)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp"}
_pipeline = None


def get_pipeline() -> NutritionPipeline:
    global _pipeline
    if _pipeline is None:
        set_global_determinism()
        ensure_runtime_dirs()
        _pipeline = NutritionPipeline()
    return _pipeline


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/api/health", methods=["GET"])
def health_check():
    return jsonify(
        {
            "status": "ok",
            "service": "NutriVision API",
            "version": API_VERSION,
            "disclaimer": DISCLAIMER,
        }
    )


@app.route("/api/model-info", methods=["GET"])
def model_info():
    try:
        pipeline = get_pipeline()
        return jsonify({"status": "ok", "model": pipeline.classifier.get_model_info()})
    except Exception as exc:
        return jsonify({"status": "error", "message": str(exc)}), 500


@app.route("/api/benchmark/latest", methods=["GET"])
def benchmark_latest():
    summary = get_latest_benchmark_summary()
    return jsonify({"status": "ok", "benchmark": summary})


@app.route("/api/analyze", methods=["POST"])
def analyze_food():
    if "image" not in request.files:
        return (
            jsonify(
                {
                    "status": "error",
                    "message": "No image file provided. Send multipart form key 'image'.",
                }
            ),
            400,
        )

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"status": "error", "message": "No file selected."}), 400

    if not allowed_file(file.filename):
        return (
            jsonify(
                {
                    "status": "error",
                    "message": f"File type not allowed. Accepted: {', '.join(sorted(ALLOWED_EXTENSIONS))}",
                }
            ),
            400,
        )

    try:
        image_bytes = file.read()
        result = get_pipeline().analyze(image_bytes)
        return jsonify({"status": "ok", **result})
    except Exception as exc:
        return jsonify({"status": "error", "message": f"Analysis failed: {exc}"}), 500


@app.route("/api/foods", methods=["GET"])
def list_foods():
    foods = get_all_foods()
    return jsonify({"status": "ok", "foods": foods, "count": len(foods)})


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  NutriVision API Server")
    print("=" * 60)
    print("  POST /api/analyze")
    print("  GET  /api/health")
    print("  GET  /api/model-info")
    print("  GET  /api/foods")
    print("  GET  /api/benchmark/latest")
    print("=" * 60 + "\n")
    get_pipeline()
    app.run(debug=True, host="0.0.0.0", port=5001)

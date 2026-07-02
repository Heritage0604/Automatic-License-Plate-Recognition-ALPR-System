# ============================================================
# Flask dashboard server
# ============================================================

import os
import numpy as np
import cv2
from flask import Flask, request, jsonify, render_template

import pipeline

app = Flask(__name__)
pipeline.init_database()


def _read_upload_to_image(file_storage) -> np.ndarray:
    data = file_storage.read()
    arr = np.frombuffer(data, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def _float_arg(form, key, default):
    try:
        return float(form.get(key, default))
    except (TypeError, ValueError):
        return default


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/detect", methods=["POST"])
def api_detect():
    """Upload-an-image detection."""
    if "image" not in request.files:
        return jsonify({"error": "No image file provided."}), 400

    image = _read_upload_to_image(request.files["image"])
    if image is None:
        return jsonify({"error": "Could not decode image."}), 400

    vehicle_conf = _float_arg(request.form, "vehicle_conf", 0.35)
    plate_conf   = _float_arg(request.form, "plate_conf", 0.40)
    ocr_conf     = _float_arg(request.form, "ocr_conf", 0.50)

    result = pipeline.process_image(
        image, source="upload",
        vehicle_conf_threshold=vehicle_conf,
        plate_conf_threshold=plate_conf,
        ocr_conf_threshold=ocr_conf,
        save_to_db=True,
    )
    return jsonify(result)


@app.route("/api/detect_frame", methods=["POST"])
def api_detect_frame():
    """Live-camera frame detection. Pass save=true to persist a capture."""
    payload = request.get_json(silent=True) or {}
    image_b64 = payload.get("image")
    if not image_b64:
        return jsonify({"error": "No image data provided."}), 400

    try:
        image = pipeline.decode_image_b64(image_b64)
    except Exception:
        return jsonify({"error": "Could not decode image."}), 400

    if image is None:
        return jsonify({"error": "Could not decode image."}), 400

    vehicle_conf = float(payload.get("vehicle_conf", 0.35))
    plate_conf   = float(payload.get("plate_conf", 0.40))
    ocr_conf     = float(payload.get("ocr_conf", 0.50))
    save = bool(payload.get("save", False))

    result = pipeline.process_image(
        image, source="live",
        vehicle_conf_threshold=vehicle_conf,
        plate_conf_threshold=plate_conf,
        ocr_conf_threshold=ocr_conf,
        save_to_db=save,
    )
    return jsonify(result)


@app.route("/api/records", methods=["GET"])
def api_list_records():
    return jsonify(pipeline.list_detections())


@app.route("/api/records/recent", methods=["GET"])
def api_recent_records():
    limit = int(request.args.get("limit", 5))
    return jsonify(pipeline.list_detections()[:limit])


@app.route("/api/stats", methods=["GET"])
def api_stats():
    return jsonify(pipeline.get_stats())


@app.route("/api/records/<int:row_id>", methods=["PUT"])
def api_update_record(row_id):
    fields = request.get_json(silent=True) or {}
    ok = pipeline.update_detection(row_id, fields)
    if not ok:
        return jsonify({"error": "Record not found or no valid fields supplied."}), 404
    return jsonify({"success": True})


@app.route("/api/records/<int:row_id>", methods=["DELETE"])
def api_delete_record(row_id):
    ok = pipeline.delete_detection(row_id)
    if not ok:
        return jsonify({"error": "Record not found."}), 404
    return jsonify({"success": True})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)

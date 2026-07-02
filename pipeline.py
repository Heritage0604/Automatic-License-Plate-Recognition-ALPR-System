# ============================================================
# Core pipeline: vehicle detection, plate detection, OCR, DB
# Refactored from the notebook script for use inside a Flask app.
# Confidence thresholds are now passed per-call instead of being
# hardcoded constants, so the dashboard sliders can control them.
# ============================================================

import os
import sqlite3
import datetime
import base64

import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR
from inference_sdk import InferenceHTTPClient

# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

API_KEY = os.environ.get("ROBOFLOW_API_KEY", "ty5V2dRxZ8ex89lDu7z6")
API_URL = "https://serverless.roboflow.com"

VEHICLE_MODEL_ID       = "esp32-cam-9ojb1/1"
LICENSE_PLATE_MODEL_ID = "license-plate-recognition-rxg4e/11"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.environ.get("DB_PATH", os.path.join(BASE_DIR, "license_plate_database.db"))

_client = None
_ocr_engine = None


def get_client() -> InferenceHTTPClient:
    global _client
    if _client is None:
        _client = InferenceHTTPClient(api_url=API_URL, api_key=API_KEY)
    return _client


def get_ocr_engine() -> RapidOCR:
    """
    Lazy-initialise RapidOCR once and reuse across calls.
    First call downloads the small ONNX model files (~tens of MB) into
    a local cache, so the very first detection will be slower.
    """
    global _ocr_engine
    if _ocr_engine is None:
        _ocr_engine = RapidOCR()
    return _ocr_engine


# ------------------------------------------------------------
# Database
# ------------------------------------------------------------

def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_database() -> None:
    conn = get_conn()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS detections (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp       TEXT    NOT NULL,
            source          TEXT    NOT NULL DEFAULT 'upload',
            image_path      TEXT,
            vehicle_label   TEXT,
            vehicle_conf    REAL,
            plate_conf      REAL,
            ocr_text        TEXT,
            ocr_conf        REAL,
            thumbnail       TEXT
        )
    """)
    conn.commit()
    conn.close()


def save_detection(source, image_path, vehicle_label, vehicle_conf,
                    plate_conf, ocr_text, ocr_conf, thumbnail_b64=None) -> int:
    conn = get_conn()
    cur = conn.execute("""
        INSERT INTO detections
            (timestamp, source, image_path, vehicle_label, vehicle_conf,
             plate_conf, ocr_text, ocr_conf, thumbnail)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        datetime.datetime.now().isoformat(timespec="seconds"),
        source, image_path, vehicle_label, vehicle_conf,
        plate_conf, ocr_text, ocr_conf, thumbnail_b64,
    ))
    conn.commit()
    row_id = cur.lastrowid
    conn.close()
    return row_id


def get_stats() -> dict:
    conn = get_conn()
    today = datetime.date.today().isoformat()

    total_detections = conn.execute("SELECT COUNT(*) FROM detections").fetchone()[0]

    cars_today = conn.execute(
        "SELECT COUNT(*) FROM detections WHERE timestamp LIKE ? AND vehicle_label IS NOT NULL",
        (f"{today}%",),
    ).fetchone()[0]

    plates_today = conn.execute(
        "SELECT COUNT(*) FROM detections WHERE timestamp LIKE ? AND ocr_text IS NOT NULL AND ocr_text != ''",
        (f"{today}%",),
    ).fetchone()[0]

    avg_ocr = conn.execute(
        "SELECT AVG(ocr_conf) FROM detections WHERE ocr_text IS NOT NULL AND ocr_text != ''"
    ).fetchone()[0]

    conn.close()
    return {
        "total_detections": total_detections,
        "cars_today": cars_today,
        "plates_today": plates_today,
        "avg_ocr_conf": round(avg_ocr, 3) if avg_ocr is not None else 0.0,
    }


def list_detections() -> list[dict]:
    conn = get_conn()
    rows = conn.execute("SELECT * FROM detections ORDER BY id DESC").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def update_detection(row_id: int, fields: dict) -> bool:
    allowed = {"vehicle_label", "vehicle_conf", "plate_conf", "ocr_text", "ocr_conf"}
    updates = {k: v for k, v in fields.items() if k in allowed}
    if not updates:
        return False
    conn = get_conn()
    set_clause = ", ".join(f"{k} = ?" for k in updates)
    values = list(updates.values()) + [row_id]
    cur = conn.execute(f"UPDATE detections SET {set_clause} WHERE id = ?", values)
    conn.commit()
    changed = cur.rowcount > 0
    conn.close()
    return changed


def delete_detection(row_id: int) -> bool:
    conn = get_conn()
    cur = conn.execute("DELETE FROM detections WHERE id = ?", (row_id,))
    conn.commit()
    changed = cur.rowcount > 0
    conn.close()
    return changed


# ------------------------------------------------------------
# Detection helpers
# ------------------------------------------------------------

def detect_vehicles(image: np.ndarray, conf_threshold: float) -> list[dict]:
    client = get_client()
    result = client.infer(image, model_id=VEHICLE_MODEL_ID)
    return [p for p in result.get("predictions", []) if p.get("confidence", 0) >= conf_threshold]


def detect_license_plates(image: np.ndarray, conf_threshold: float) -> list[dict]:
    client = get_client()
    result = client.infer(image, model_id=LICENSE_PLATE_MODEL_ID)
    return [p for p in result.get("predictions", []) if p.get("confidence", 0) >= conf_threshold]


def crop_region(image: np.ndarray, prediction: dict, padding: int = 10) -> np.ndarray:
    h, w = image.shape[:2]
    cx, cy = int(prediction["x"]), int(prediction["y"])
    bw, bh = int(prediction["width"]), int(prediction["height"])
    x1 = max(0, cx - bw // 2 - padding)
    y1 = max(0, cy - bh // 2 - padding)
    x2 = min(w, cx + bw // 2 + padding)
    y2 = min(h, cy + bh // 2 + padding)
    return image[y1:y2, x1:x2]


def preprocess_plate(plate_crop: np.ndarray) -> np.ndarray:
    if plate_crop is None or plate_crop.size == 0:
        return plate_crop
    h, w = plate_crop.shape[:2]
    plate = cv2.resize(plate_crop, (w * 3, h * 3), interpolation=cv2.INTER_CUBIC)
    grey = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    grey = clahe.apply(grey)
    grey = cv2.fastNlMeansDenoising(grey, h=10)
    blur = cv2.GaussianBlur(grey, (0, 0), 3)
    grey = cv2.addWeighted(grey, 1.5, blur, -0.5, 0)
    _, binary = cv2.threshold(grey, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)


def run_ocr(image_crop: np.ndarray, ocr_conf_threshold: float) -> tuple[str, float]:
    """
    Runs RapidOCR (ONNXRuntime backend) on a BGR crop and filters
    recognised text lines by confidence (0-1 scale).

    RapidOCR's callable engine accepts a BGR NumPy array directly and
    returns (result, elapse) where result is a list of
    [box_points, text, score] or None if nothing was found.
    """
    if image_crop is None or image_crop.size == 0:
        return "", 0.0

    engine = get_ocr_engine()
    result, _ = engine(image_crop)

    if not result:
        return "", 0.0

    texts, confs = [], []
    for _box, text, score in result:
        text = (text or "").strip()
        score = float(score)
        if text and score >= ocr_conf_threshold:
            texts.append(text)
            confs.append(score)

    combined_text = "".join(texts)  # plates usually have no internal spaces
    avg_conf = float(np.mean(confs)) if confs else 0.0
    return combined_text, avg_conf


# ------------------------------------------------------------
# Image encode helpers
# ------------------------------------------------------------

def encode_image_b64(image: np.ndarray, ext: str = ".jpg") -> str:
    if image is None or image.size == 0:
        return ""
    ok, buf = cv2.imencode(ext, image)
    if not ok:
        return ""
    return base64.b64encode(buf).decode("utf-8")


def decode_image_b64(data_url_or_b64: str) -> np.ndarray:
    if "," in data_url_or_b64 and data_url_or_b64.strip().startswith("data:"):
        data_url_or_b64 = data_url_or_b64.split(",", 1)[1]
    raw = base64.b64decode(data_url_or_b64)
    arr = np.frombuffer(raw, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def draw_boxes(image: np.ndarray, vehicles: list[dict]) -> np.ndarray:
    annotated = image.copy()
    for v in vehicles:
        cx, cy = v["x"], v["y"]
        bw, bh = v["width"], v["height"]
        x1, y1 = int(cx - bw / 2), int(cy - bh / 2)
        x2, y2 = int(cx + bw / 2), int(cy + bh / 2)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 136), 2)
        label = f"{v.get('class', 'vehicle')} {v.get('confidence', 0):.0%}"
        cv2.putText(annotated, label, (x1, max(0, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 136), 2, cv2.LINE_AA)
    return annotated


# ------------------------------------------------------------
# Main pipeline entry point
# ------------------------------------------------------------

def process_image(
    image: np.ndarray,
    source: str,
    vehicle_conf_threshold: float,
    plate_conf_threshold: float,
    ocr_conf_threshold: float,
    save_to_db: bool = True,
) -> dict:
    """
    Runs the full detect -> crop -> OCR -> save pipeline on an in-memory
    BGR image and returns a JSON-serialisable summary, including a
    base64-encoded annotated image for display in the dashboard.
    """
    vehicles = detect_vehicles(image, vehicle_conf_threshold)
    annotated = draw_boxes(image, vehicles)

    vehicle_results = []

    if not vehicles:
        if save_to_db:
            save_detection(source, None, None, 0.0, 0.0, None, 0.0,
                            thumbnail_b64=encode_image_b64(annotated))
        return {
            "annotated_image": encode_image_b64(annotated),
            "vehicles": [],
        }

    for vehicle in vehicles:
        v_label = vehicle.get("class", "vehicle")
        v_conf = vehicle.get("confidence", 0.0)
        vehicle_crop = crop_region(image, vehicle, padding=15)

        plates = detect_license_plates(vehicle_crop, plate_conf_threshold)

        plate_results = []

        if not plates:
            if save_to_db:
                save_detection(source, None, v_label, v_conf, 0.0, None, 0.0,
                                thumbnail_b64=encode_image_b64(vehicle_crop))
        else:
            for plate in plates:
                p_conf = plate.get("confidence", 0.0)
                plate_crop_raw = crop_region(vehicle_crop, plate, padding=5)
                plate_crop_pp = preprocess_plate(plate_crop_raw)

                ocr_text, ocr_conf = run_ocr(plate_crop_pp, ocr_conf_threshold)
                if not ocr_text.strip():
                    ocr_text, ocr_conf = run_ocr(plate_crop_raw, ocr_conf_threshold)

                row_id = None
                if save_to_db:
                    row_id = save_detection(
                        source, None, v_label, v_conf, p_conf,
                        ocr_text, ocr_conf,
                        thumbnail_b64=encode_image_b64(plate_crop_pp),
                    )

                plate_results.append({
                    "id": row_id,
                    "plate_conf": p_conf,
                    "ocr_text": ocr_text,
                    "ocr_conf": ocr_conf,
                    "plate_thumb": encode_image_b64(plate_crop_pp),
                })

        vehicle_results.append({
            "label": v_label,
            "confidence": v_conf,
            "vehicle_thumb": encode_image_b64(vehicle_crop),
            "plates": plate_results,
        })

    return {
        "annotated_image": encode_image_b64(annotated),
        "vehicles": vehicle_results,
    }

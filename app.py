import os
import cv2
import json
import time
import base64
import urllib.request
import urllib.parse
from datetime import datetime
from flask import Flask, render_template, request, jsonify, Response, send_from_directory
from ultralytics import YOLO

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_CUSTOM = os.path.join(BASE_DIR, "models", "camera_trap_custom.pt")
EVIDENCE_DIR = os.path.join(BASE_DIR, "evidence", "alerts")
LOG_FILE = os.path.join(BASE_DIR, "evidence", "log.json")

os.makedirs(EVIDENCE_DIR, exist_ok=True)
os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)

# Optional Telegram Alert config (set via environment variables)
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

# Load custom Polhut model if available, otherwise fallback to YOLO11n pretrained
if os.path.exists(MODEL_CUSTOM):
    model = YOLO(MODEL_CUSTOM)
    MODEL_NAME = "camera_trap_custom.pt (Custom Trained)"
else:
    model = YOLO("yolo11n.pt")
    MODEL_NAME = "yolo11n.pt (Pretrained Base)"

# Category mapping (standard MegaDetector / Polhut Gakkum 3-tier classification)
INTRUDER_LABELS = {"person", "poacher", "hunter", "human", "manusia"}
VEHICLE_LABELS = {"car", "motorcycle", "truck", "bus", "excavator", "vehicle", "kendaraan"}
WILDLIFE_LABELS = {
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear",
    "zebra", "giraffe", "buffalo", "rhino", "tiger", "deer", "monkey", "animal", "satwa"
}


def classify_detection(label: str) -> str:
    low = label.lower()
    if low in INTRUDER_LABELS:
        return "INTRUDER"
    if low in VEHICLE_LABELS:
        return "VEHICLE"
    if low in WILDLIFE_LABELS:
        return "WILDLIFE"
    return "OTHER"


def send_telegram_alert(caption: str):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return
    try:
        url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
        data = urllib.parse.urlencode({"chat_id": TELEGRAM_CHAT_ID, "text": caption}).encode()
        urllib.request.urlopen(url, data=data, timeout=5)
    except Exception:
        pass


def append_log(entry: dict):
    logs = []
    if os.path.exists(LOG_FILE):
        try:
            with open(LOG_FILE, "r", encoding="utf-8") as f:
                logs = json.load(f)
        except Exception:
            logs = []
    logs.insert(0, entry)
    logs = logs[:50]
    with open(LOG_FILE, "w", encoding="utf-8") as f:
        json.dump(logs, f, indent=2, ensure_ascii=False)


def analyze_frame(frame, conf_thresh: float = 0.35, save_alert: bool = True):
    t0 = time.time()
    results = model.predict(frame, conf=conf_thresh, verbose=False)[0]
    infer_ms = round((time.time() - t0) * 1000, 1)

    detections = []
    categories = set()
    annotated = frame.copy()

    color_map = {
        "INTRUDER": (68, 71, 255),   # Red (BGR)
        "VEHICLE": (0, 200, 255),    # Amber (BGR)
        "WILDLIFE": (113, 204, 46),  # Emerald Green (BGR)
        "OTHER": (220, 220, 220),
    }

    for box in results.boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        label = results.names[cls_id]
        cat = classify_detection(label)
        categories.add(cat)

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        col = color_map.get(cat, (200, 200, 200))
        cv2.rectangle(annotated, (x1, y1), (x2, y2), col, 3)

        tag_text = f"{cat}: {label} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(tag_text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        cv2.rectangle(annotated, (x1, max(0, y1 - th - 10)), (x1 + tw + 10, y1), col, -1)
        cv2.putText(annotated, tag_text, (x1 + 5, max(th + 2, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 2)

        detections.append({"label": label, "category": cat, "confidence": round(conf * 100, 1)})

    if "INTRUDER" in categories:
        status = "ALERT_INTRUDER"
        status_text = "🚨 BAHAYA: MANUSIA / POTENSI PEMBURU TERDETEKSI!"
    elif "VEHICLE" in categories:
        status = "ALERT_VEHICLE"
        status_text = "⚠️ PERINGATAN: KENDARAAN ILEGAL DI KAWASAN HUTAN!"
    elif "WILDLIFE" in categories:
        status = "WILDLIFE"
        status_text = "🐾 SATWA LIAR TERDETEKSI (MONITORING AMAN)"
    else:
        status = "EMPTY"
        status_text = "🍃 FRAME KOSONG / ANGIN (OTOMATIS DI-SKIP)"

    evidence_file = None
    if save_alert and status in ("ALERT_INTRUDER", "ALERT_VEHICLE"):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        evidence_file = f"{status.lower()}_{ts}.jpg"
        cv2.imwrite(os.path.join(EVIDENCE_DIR, evidence_file), annotated)
        send_telegram_alert(f"[SMART CAMERA TRAP ALERT]\n{status_text}\nWaktu: {ts}\nDeteksi: {len(detections)} objek")

    if status != "EMPTY" and save_alert:
        append_log({
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "status": status,
            "status_text": status_text,
            "detections": detections,
            "evidence_file": evidence_file,
            "infer_ms": infer_ms,
        })

    return annotated, status, status_text, detections, infer_ms, evidence_file


@app.route("/")
def index():
    logs = []
    if os.path.exists(LOG_FILE):
        try:
            with open(LOG_FILE, "r", encoding="utf-8") as f:
                logs = json.load(f)
        except Exception:
            logs = []
    return render_template("index.html", model_name=MODEL_NAME, logs=logs[:10])


@app.route("/api/detect", methods=["POST"])
def api_detect():
    if "image" not in request.files:
        return jsonify({"error": "File gambar tidak ditemukan"}), 400
    file = request.files["image"]
    conf = float(request.form.get("conf", 0.35))

    import numpy as np
    arr = np.frombuffer(file.read(), np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({"error": "Format gambar tidak valid"}), 400

    annotated, status, status_text, detections, infer_ms, evidence_file = analyze_frame(frame, conf_thresh=conf, save_alert=True)
    _, buf = cv2.imencode(".jpg", annotated)
    b64_img = base64.b64encode(buf).decode("utf-8")

    return jsonify({
        "status": status,
        "status_text": status_text,
        "detections": detections,
        "infer_ms": infer_ms,
        "evidence_file": evidence_file,
        "image_b64": f"data:image/jpeg;base64,{b64_img}",
    })


@app.route("/evidence/<path:filename>")
def serve_evidence(filename):
    return send_from_directory(EVIDENCE_DIR, filename)


def gen_stream(source):
    cap = cv2.VideoCapture(source)
    last_alert_t = 0
    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            now = time.time()
            should_save = (now - last_alert_t) > 10.0
            annotated, status, _, _, _, saved = analyze_frame(frame, conf_thresh=0.40, save_alert=should_save)
            if saved:
                last_alert_t = now
            _, buf = cv2.imencode(".jpg", annotated)
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n")
    finally:
        cap.release()


@app.route("/video_feed")
def video_feed():
    src = request.args.get("source", "0")
    source = int(src) if src.isdigit() else src
    return Response(gen_stream(source), mimetype="multipart/x-mixed-replace; boundary=frame")


if __name__ == "__main__":
    print(f"[AI SMART CAMERA TRAP] Model aktif: {MODEL_NAME}")
    print("Buka dashboard di: http://127.0.0.1:5000")
    app.run(host="0.0.0.0", port=5000, debug=False)

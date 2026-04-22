import os
import cv2
import time
import uuid
import threading
from datetime import datetime
from collections import defaultdict
from ultralytics import YOLO

from services.config import (
    CAMERA_SOURCE, MODEL_PATH, CONFIDENCE_THRESHOLD,
    SAVE_DIR, TARGET_CLASSES, MIN_CONSECUTIVE_FRAMES,
    ALERT_COOLDOWN_SECONDS, CAMERA_RECONNECT_SECONDS
)
from services.event_repository import save_event

# Shared state
last_frame = None
last_frame_lock = threading.Lock()
camera_online = False
detection_state = defaultdict(int)
last_alert_time = defaultdict(lambda: 0.0)

model = None

def load_model():
    global model
    model = YOLO(MODEL_PATH)

def draw_box(frame, x1, y1, x2, y2, label, conf):
    text = f"{label} {conf:.2f}"
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(frame, text, (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

def should_alert(label):
    return (time.time() - last_alert_time[label]) > ALERT_COOLDOWN_SECONDS

def process_stream():
    global last_frame, camera_online

    while True:
        cap = cv2.VideoCapture(CAMERA_SOURCE)
        if not cap.isOpened():
            print(f"[CÂMERA] Falha ao abrir. Reconectando em {CAMERA_RECONNECT_SECONDS}s...")
            camera_online = False
            time.sleep(CAMERA_RECONNECT_SECONDS)
            continue

        camera_online = True
        print(f"[CÂMERA] Conectada: {CAMERA_SOURCE}")

        while True:
            ok, frame = cap.read()
            if not ok:
                print("[CÂMERA] Frame perdido. Reconectando...")
                camera_online = False
                break

            results = model(frame, conf=CONFIDENCE_THRESHOLD, verbose=False)
            found_labels = set()
            best_conf = {}

            for result in results:
                boxes = result.boxes
                if boxes is None:
                    continue
                for box in boxes:
                    cls_id = int(box.cls[0].item())
                    conf = float(box.conf[0].item())
                    label = model.names[cls_id]
                    if label not in TARGET_CLASSES:
                        continue
                    found_labels.add(label)
                    if label not in best_conf or conf > best_conf[label]:
                        best_conf[label] = conf
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    draw_box(frame, x1, y1, x2, y2, label, conf)

            for label in TARGET_CLASSES:
                if label in found_labels:
                    detection_state[label] += 1
                else:
                    detection_state[label] = 0

            for label in found_labels:
                if detection_state[label] >= MIN_CONSECUTIVE_FRAMES and should_alert(label):
                    event_id = str(uuid.uuid4())[:8]
                    filename = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{label}_{event_id}.jpg"
                    filepath = os.path.join(SAVE_DIR, filename)
                    cv2.imwrite(filepath, frame)
                    save_event(event_id, label, best_conf.get(label, 0.0), f"/static/captures/{filename}")
                    last_alert_time[label] = time.time()
                    print(f"[ALERTA] {label} detectado! conf={best_conf.get(label, 0):.2f}")

            with last_frame_lock:
                last_frame = frame.copy()

            time.sleep(0.05)

        cap.release()
        time.sleep(CAMERA_RECONNECT_SECONDS)

def get_current_frame():
    with last_frame_lock:
        return last_frame.copy() if last_frame is not None else None

def is_camera_online():
    return camera_online

def start_monitor():
    load_model()
    thread = threading.Thread(target=process_stream, daemon=True)
    thread.start()

def generate_mjpeg():
    while True:
        frame = get_current_frame()
        if frame is not None:
            ok, buffer = cv2.imencode(".jpg", frame)
            if ok:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n"
                    + buffer.tobytes()
                    + b"\r\n"
                )
        time.sleep(0.1)

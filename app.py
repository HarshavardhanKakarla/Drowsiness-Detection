import base64
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request

from detect_alone import StandaloneDrowsinessDetector

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB upload limit


@app.after_request
def add_permissions_headers(response):
    response.headers.setdefault("Permissions-Policy", "camera=(self)")
    return response

# Shared detector provides a single MediaPipe FaceMesh instance and landmark math
# to stay well within Render free tier's 512 MB RAM limit.
_detector = StandaloneDrowsinessDetector(refine_landmarks=False)
_face_mesh_lock = threading.Lock()

MAX_SESSIONS = 50
_sessions: "OrderedDict[str, SessionState]" = OrderedDict()
_sessions_lock = threading.Lock()


@dataclass
class SessionState:
    ear_counter: int = 0
    yawn_counter: int = 0
    total_blinks: int = 0
    total_yawns: int = 0
    drowsiness_events: int = 0
    drowsiness_detected: bool = False
    yawn_detected: bool = False
    ear_history: deque = field(default_factory=lambda: deque(maxlen=30))
    mar_history: deque = field(default_factory=lambda: deque(maxlen=30))
    last_seen: float = field(default_factory=time.time)


def get_session(session_id: str) -> SessionState:
    """Return or create bounded per-client state."""
    with _sessions_lock:
        if session_id in _sessions:
            state = _sessions.pop(session_id)
            state.last_seen = time.time()
            _sessions[session_id] = state
            return state
        state = SessionState()
        _sessions[session_id] = state
        while len(_sessions) > MAX_SESSIONS:
            _sessions.popitem(last=False)
        return state


def decode_image_from_request() -> np.ndarray | None:
    """Decode an uploaded file or base64 data URL into a BGR OpenCV image."""
    if "file" in request.files:
        file_bytes = request.files["file"].read()
        if not file_bytes:
            return None
        arr = np.frombuffer(file_bytes, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)

    payload = request.get_json(silent=True) or {}
    data_url = payload.get("image")
    if not data_url:
        return None
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]
    img_bytes = base64.b64decode(data_url)
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def encode_jpeg_data_url(frame: np.ndarray, quality: int = 80) -> str:
    """Encode a BGR OpenCV image as a base64 JPEG data URL."""
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def analyze_frame(
    frame: np.ndarray,
    state: SessionState,
    ear_thresh: float,
    mar_thresh: float,
    consec_frames: int,
    yawn_frames: int,
    draw: bool = True,
) -> dict:
    """Run MediaPipe FaceMesh on one frame and update session metrics."""
    # Cap resolution to keep latency and memory low on free CPU tiers
    h, w = frame.shape[:2]
    max_dim = 640
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
        h, w = frame.shape[:2]

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    with _face_mesh_lock:
        results = _detector.face_mesh.process(rgb_frame)

    ear = 0.3
    mar = 0.3
    face_detected = bool(results.multi_face_landmarks)

    if face_detected:
        face_landmarks = results.multi_face_landmarks[0]
        left_eye = [face_landmarks.landmark[i] for i in _detector.LEFT_EYE_IDXS]
        right_eye = [face_landmarks.landmark[i] for i in _detector.RIGHT_EYE_IDXS]
        mouth = [face_landmarks.landmark[i] for i in _detector.MOUTH_IDXS]

        left_ear = _detector.calculate_ear(left_eye, w, h)
        right_ear = _detector.calculate_ear(right_eye, w, h)
        ear = (left_ear + right_ear) / 2.0
        mar = _detector.calculate_mar(mouth, w, h)

        state.ear_history.append(ear)
        state.mar_history.append(mar)
        avg_ear = float(np.mean(list(state.ear_history)[-5:])) if len(state.ear_history) >= 5 else ear
        avg_mar = float(np.mean(list(state.mar_history)[-5:])) if len(state.mar_history) >= 5 else mar

        if avg_ear < ear_thresh:
            state.ear_counter += 1
            if state.ear_counter >= consec_frames:
                if not state.drowsiness_detected:
                    state.drowsiness_events += 1
                state.drowsiness_detected = True
        else:
            if state.ear_counter > 0 and state.drowsiness_detected:
                state.total_blinks += 1
            state.ear_counter = 0
            state.drowsiness_detected = False

        if avg_mar > mar_thresh:
            state.yawn_counter += 1
            if state.yawn_counter >= yawn_frames:
                if not state.yawn_detected:
                    state.total_yawns += 1
                state.yawn_detected = True
        else:
            state.yawn_counter = 0
            state.yawn_detected = False

        if draw:
            _detector.draw_landmarks(frame, face_landmarks, w, h)
    else:
        state.ear_counter = 0
        state.yawn_counter = 0
        state.drowsiness_detected = False
        state.yawn_detected = False

    response = {
        "face_detected": face_detected,
        "ear": round(float(ear), 3),
        "mar": round(float(mar), 3),
        "drowsy": state.drowsiness_detected,
        "yawn": state.yawn_detected,
        "total_blinks": state.total_blinks,
        "total_yawns": state.total_yawns,
        "drowsiness_events": state.drowsiness_events,
    }
    if draw:
        response["image"] = encode_jpeg_data_url(frame)
    return response


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


@app.route("/favicon.ico")
def favicon():
    return ("", 204)


@app.route("/api/process_frame", methods=["POST"])
def process_frame():
    frame = decode_image_from_request()
    if frame is None:
        return jsonify({"error": "Invalid or missing image"}), 400

    payload = request.get_json(silent=True) or {}
    form = request.form
    session_id = str(payload.get("session_id") or form.get("session_id") or "default")[:64]

    try:
        ear_thresh = float(payload.get("ear_thresh") or form.get("ear_thresh") or 0.3)
        mar_thresh = float(payload.get("mar_thresh") or form.get("mar_thresh") or 0.6)
        consec_frames = int(payload.get("consec_frames") or form.get("consec_frames") or 15)
        yawn_frames = int(payload.get("yawn_frames") or form.get("yawn_frames") or 10)
    except (TypeError, ValueError):
        return jsonify({"error": "Invalid threshold parameter"}), 400

    return_image = payload.get("return_image", True)
    if isinstance(return_image, str):
        return_image = return_image.lower() != "false"

    # For single uploaded images, evaluate immediately without waiting for N consecutive frames
    is_single_image = "file" in request.files
    if is_single_image:
        temp_state = SessionState()
        result = analyze_frame(frame, temp_state, ear_thresh, mar_thresh, 1, 1, draw=True)
    else:
        state = get_session(session_id)
        result = analyze_frame(
            frame,
            state,
            ear_thresh,
            mar_thresh,
            max(1, consec_frames),
            max(1, yawn_frames),
            draw=bool(return_image),
        )
    return jsonify(result)


@app.route("/api/reset", methods=["POST"])
def reset_session():
    payload = request.get_json(silent=True) or {}
    session_id = str(payload.get("session_id") or "default")[:64]
    with _sessions_lock:
        _sessions.pop(session_id, None)
    return jsonify({"status": "reset", "session_id": session_id})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)


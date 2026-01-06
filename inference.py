import os
import threading
from typing import List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort

# =========================
# Konfigurasi FaceNet512 ONNX
# =========================
MODEL_PATH = os.getenv("FACENET_ONNX_PATH", "models/facenet512.onnx")
INPUT_SIZE: Tuple[int, int] = (160, 160)
EPS = 1e-6

# =========================
# Face Detection (OpenCV Haar)
# =========================
FACE_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
_face_cascade = cv2.CascadeClassifier(FACE_CASCADE_PATH)

FACE_MARGIN = 0.25      # margin crop 25%
MIN_FACE_SIZE = 80      # minimal ukuran wajah (px)

# =========================
# Global ONNX Session
# =========================
_ort_session: Optional[ort.InferenceSession] = None
_session_lock = threading.Lock()


def load_model() -> None:
    """Load model ONNX sekali saja."""
    global _ort_session

    with _session_lock:
        if _ort_session is not None:
            return

        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Model file '{MODEL_PATH}' not found. "
                "Put facenet512.onnx inside models/ or set FACENET_ONNX_PATH."
            )

        providers = ["CPUExecutionProvider"]
        _ort_session = ort.InferenceSession(MODEL_PATH, providers=providers)
        print(f"[inference] FaceNet512 loaded: {MODEL_PATH}")


# =========================
# Helper: Standardization
# =========================
def _per_image_standardization(img: np.ndarray) -> np.ndarray:
    mean = np.mean(img)
    std = np.std(img)
    return (img - mean) / (std + EPS)


# =========================
# Helper: Face Crop
# =========================
def _crop_single_face(bgr: np.ndarray) -> np.ndarray:
    """
    Deteksi & crop 1 wajah saja.
    Raise ValueError jika:
      - tidak ada wajah
      - lebih dari 1 wajah
      - wajah terlalu kecil (jauh)
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    faces = _face_cascade.detectMultiScale(
        gray, scaleFactor=1.2, minNeighbors=5
    )

    if faces is None or len(faces) == 0:
        raise ValueError("No face detected")

    if len(faces) > 1:
        raise ValueError("Multiple faces detected")

    x, y, w, h = faces[0]

    # if w < MIN_FACE_SIZE or h < MIN_FACE_SIZE:
    #     raise ValueError("Face too small / too far from camera")

    H, W = bgr.shape[:2]
    mx = int(w * FACE_MARGIN)
    my = int(h * FACE_MARGIN)

    x1 = max(0, x - mx)
    y1 = max(0, y - my)
    x2 = min(W, x + w + mx)
    y2 = min(H, y + h + my)

    return bgr[y1:y2, x1:x2]


# =========================
# Preprocessing
# =========================
def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """
    bytes -> decode -> detect face -> crop -> RGB -> resize -> standardize -> NHWC
    Output: float32 (1,160,160,3)
    """
    nparr = np.frombuffer(image_bytes, np.uint8)
    bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Could not decode image bytes")

    # 1. Crop wajah
    face_bgr = _crop_single_face(bgr)

    # 2. BGR -> RGB
    rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)

    # 3. Resize
    rgb = cv2.resize(rgb, INPUT_SIZE, interpolation=cv2.INTER_AREA)

    # 4. Float + standardize
    img = rgb.astype(np.float32)
    img = _per_image_standardization(img)

    # 5. Batch dim (NHWC)
    return np.expand_dims(img, axis=0)


# =========================
# Layout Detection
# =========================
def _detect_input_layout(session: ort.InferenceSession) -> str:
    inp = session.get_inputs()[0]
    shape = inp.shape
    try:
        if len(shape) == 4:
            if shape[3] == 3:
                return "NHWC"
            if shape[1] == 3:
                return "NCHW"
    except Exception:
        pass
    return "NHWC"


# =========================
# Main API
# =========================
def get_embedding(image_bytes: bytes) -> List[float]:
    """
    image -> preprocess (face-cropped) -> ONNX -> embedding
    Return: list[float]
    """
    global _ort_session
    if _ort_session is None:
        load_model()

    assert _ort_session is not None

    input_tensor = preprocess_image(image_bytes)

    layout = _detect_input_layout(_ort_session)
    if layout == "NCHW":
        input_tensor = np.transpose(input_tensor, (0, 3, 1, 2))

    input_name = _ort_session.get_inputs()[0].name
    outputs = _ort_session.run(None, {input_name: input_tensor})

    if not outputs:
        raise RuntimeError("ONNX inference returned no outputs")

    emb = np.asarray(outputs[0], dtype=np.float32).reshape(-1)
    return emb.tolist()

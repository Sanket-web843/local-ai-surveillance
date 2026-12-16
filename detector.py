"""
detector.py — Core computer vision module for vehicle-guard-mvp.

Provides:
1. CameraStream: Thread-safe 1280x720 / native-resolution camera reader for
   USB webcams and IP/RTSP streams, dropping stale frames to prevent lag.
2. FaceRecognizer: Lightweight CPU face detection & recognition using OpenCV
   YuNet (FaceDetectorYN) and SFace (FaceRecognizerSF) with ONNX weights in models/.
3. analyze_vehicle_with_vlm: Optional Gemini Flash / OpenAI-compatible Vision API
   helper with automatic fallback to local mode.
4. VehicleDetector: Multi-vehicle & multi-plate detector/tracker with contour
   plate-ROI refinement, strict Indian plate validation, and NO_PLATE alerting.
"""

from __future__ import annotations

import base64
import json
import os
import re
import threading
import time
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Optional, Union

# Disable oneDNN/MKLDNN on Windows to avoid Paddle PIR attribute conversion errors
os.environ["FLAGS_use_mkldnn"] = "0"
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"

import cv2
import numpy as np
import requests
from paddleocr import PaddleOCR
from ultralytics import YOLO

TARGET_CLASSES: dict[int, str] = {
    0: "person",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

INDIAN_PLATE_REGEX = re.compile(r"^[A-Z]{2}[0-9]{1,2}[A-Z]{1,3}[0-9]{4}$")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
SFACE_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_recognition_sface/face_recognition_sface_2021dec.onnx"
)


@dataclass
class PlateCandidate:
    """Structured result for a single detected number plate candidate."""

    bbox: tuple[int, int, int, int]
    crop: np.ndarray
    ocr_text: str
    confidence: float
    is_valid_format: bool
    matched_track_id: Optional[int] = None


@dataclass
class DetectionResult:
    """Structured result for a single tracked object in a frame."""

    track_id: Optional[int]
    label: str  # "person", "car", or "motorcycle"
    confidence: float
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2) in display frame coords
    color: Optional[str] = None
    plate_text: Optional[str] = None
    plate_valid: bool = False
    no_plate_frames: int = 0
    no_plate_alert: bool = False
    person_name: Optional[str] = None
    face_score: float = 0.0
    vlm_description: Optional[str] = None
    upper_body_color: str = ""
    face_crop: Optional[np.ndarray] = None
    observed_activity: str = "Normal Entry"
    duration_sec: float = 0.0
    severity: str = "Low"
    arrival_mode: str = "On Foot"
    linked_vehicle: Optional[dict[str, str]] = None


def scan_usb_cameras(max_index: int = 5) -> list[int]:
    """Probe USB camera indices 0..max_index on Windows and return available ones."""
    available: list[int] = []
    for idx in range(max_index + 1):
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                available.append(idx)
        cap.release()
    return available


class CameraStream:
    """Thread-safe video stream reader keeping only the latest crisp frame."""

    def __init__(self, source: Union[int, str] = 0) -> None:
        self.source = source
        self._cap: Optional[cv2.VideoCapture] = None
        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._ret: bool = False
        self._running: bool = False
        self._thread: Optional[threading.Thread] = None
        self.status: str = "Offline"
        self.last_seen_ts: float = 0.0
        self.fps: float = 0.0
        self._frame_times: list[float] = []

    @staticmethod
    def _candidate_stream_urls(url: str) -> list[str]:
        """Generate normalized candidate URLs for common IP Webcam formats."""
        cleaned = url.strip()
        fixed_port = re.sub(r":800(/|$)", r":8080\1", cleaned)
        candidates: list[str] = []
        for base in dict.fromkeys([cleaned, fixed_port]):
            candidates.append(base)
            if base.startswith("http"):
                stripped = base.rstrip("/")
                if stripped.endswith("/video"):
                    candidates.append(stripped[:-6] + "/videofeed")
                elif stripped.endswith("/videofeed"):
                    candidates.append(stripped[:-10] + "/video")
                elif not re.search(r"/[a-zA-Z0-9_-]+$", stripped):
                    candidates.append(stripped + "/video")
                    candidates.append(stripped + "/videofeed")
        return list(dict.fromkeys(candidates))

    def start(self) -> "CameraStream":
        """Open the video source and start the background frame-grabbing thread."""
        if self._running:
            return self

        if isinstance(self.source, int):
            self._cap = cv2.VideoCapture(self.source, cv2.CAP_DSHOW)
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if not self._cap.isOpened():
                raise RuntimeError(f"Could not open USB webcam index: {self.source}")
        else:
            opened_cap: Optional[cv2.VideoCapture] = None
            for url in self._candidate_stream_urls(str(self.source)):
                for backend in (cv2.CAP_FFMPEG, None):
                    cap = (
                        cv2.VideoCapture(url, backend)
                        if backend is not None
                        else cv2.VideoCapture(url)
                    )
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    if cap.isOpened():
                        for _ in range(5):
                            ret, frame = cap.read()
                            if ret and frame is not None:
                                opened_cap = cap
                                with self._lock:
                                    self._ret = True
                                    self._frame = frame
                                break
                            time.sleep(0.2)
                    if opened_cap is not None:
                        break
                    cap.release()
                if opened_cap is not None:
                    break

            if opened_cap is None:
                raise RuntimeError(
                    f"Could not open camera source: {self.source}. "
                    "Check that your phone and PC are on the same Wi-Fi/hotspot, "
                    "the IP address and port (usually :8080) are correct, "
                    "and the stream path ends with /video or /videofeed."
                )
            self._cap = opened_cap

        self._running = True
        self.status = "Live"
        self.last_seen_ts = time.time()
        self._thread = threading.Thread(target=self._update_loop, daemon=True)
        self._thread.start()
        return self

    def _open_capture_once(self) -> Optional[cv2.VideoCapture]:
        if isinstance(self.source, int):
            cap = cv2.VideoCapture(self.source, cv2.CAP_DSHOW)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if cap.isOpened():
                return cap
            cap.release()
            return None
        for url in self._candidate_stream_urls(str(self.source)):
            for backend in (cv2.CAP_FFMPEG, None):
                cap = cv2.VideoCapture(url, backend) if backend is not None else cv2.VideoCapture(url)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                if cap.isOpened():
                    return cap
                cap.release()
        return None

    def _update_loop(self) -> None:
        """Continuously read frames in the background with auto-reconnect backoff."""
        backoff = 0.5
        while self._running:
            if self._cap is None or not self._cap.isOpened():
                self.status = "Reconnecting"
                new_cap = self._open_capture_once()
                if new_cap is None:
                    self.status = "Offline"
                    time.sleep(backoff)
                    backoff = min(4.0, backoff * 2.0)
                    continue
                self._cap = new_cap
                backoff = 0.5

            ret, frame = self._cap.read()
            now = time.time()
            if ret and frame is not None:
                with self._lock:
                    self._ret = True
                    self._frame = frame
                self.status = "Live"
                self.last_seen_ts = now
                self._frame_times.append(now)
                self._frame_times = [t for t in self._frame_times if now - t <= 2.0]
                if len(self._frame_times) >= 2:
                    span = self._frame_times[-1] - self._frame_times[0]
                    self.fps = (len(self._frame_times) - 1) / max(span, 0.01)
                backoff = 0.5
            else:
                self.status = "Reconnecting"
                if self._cap is not None:
                    self._cap.release()
                    self._cap = None
                time.sleep(backoff)
                backoff = min(4.0, backoff * 2.0)

    def read(self) -> tuple[bool, Optional[np.ndarray]]:
        """Return the most recent frame safely."""
        with self._lock:
            if not self._ret or self._frame is None:
                return False, None
            return True, self._frame.copy()

    def stop(self) -> None:
        """Stop the background thread and release the video capture."""
        self._running = False
        self.status = "Offline"
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def release(self) -> None:
        self.stop()

    def __enter__(self) -> "CameraStream":
        return self.start()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.stop()


class FaceRecognizer:
    """
    Lightweight CPU face detector & recognizer using OpenCV YuNet + SFace.
    Downloads small ONNX weights once into models/ if missing.
    """

    def __init__(
        self,
        faces_dir: Union[str, Path] = "data/wanted_faces",
        models_dir: Union[str, Path] = "models",
        similarity_threshold: float = 0.46,
    ) -> None:
        self.faces_dir = Path(faces_dir)
        self.models_dir = Path(models_dir)
        self.similarity_threshold = similarity_threshold
        self.detector: Optional[Any] = None
        self.recognizer: Optional[Any] = None
        self._reference_features: list[tuple[str, np.ndarray]] = []
        self._init_models()
        self.reload_faces()

    def _ensure_model(self, filename: str, url: str) -> Optional[Path]:
        self.models_dir.mkdir(parents=True, exist_ok=True)
        target = self.models_dir / filename
        if target.exists() and target.stat().st_size > 0:
            return target
        try:
            urllib.request.urlretrieve(url, str(target))
            return target
        except Exception:
            return None

    def _init_models(self) -> None:
        yunet_path = self._ensure_model("face_detection_yunet_2023mar.onnx", YUNET_URL)
        sface_path = self._ensure_model("face_recognition_sface_2021dec.onnx", SFACE_URL)
        if yunet_path and sface_path and hasattr(cv2, "FaceDetectorYN") and hasattr(cv2, "FaceRecognizerSF"):
            try:
                self.detector = cv2.FaceDetectorYN.create(str(yunet_path), "", (320, 320), 0.7, 0.3, 5000)
                self.recognizer = cv2.FaceRecognizerSF.create(str(sface_path), "")
            except Exception:
                self.detector = None
                self.recognizer = None

    def reload_faces(self) -> None:
        """Load all reference faces from data/persons/<name>/ and data/wanted_faces/."""
        self._reference_features.clear()
        if self.detector is None or self.recognizer is None:
            return

        search_dirs = [Path("data/persons"), self.faces_dir]
        for base_dir in search_dirs:
            if not base_dir.exists():
                continue
            for img_path in base_dir.rglob("*"):
                if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                h, w = img.shape[:2]
                self.detector.setInputSize((w, h))
                _, faces = self.detector.detect(img)
                if faces is not None and len(faces) > 0:
                    aligned = self.recognizer.alignCrop(img, faces[0])
                    feat = self.recognizer.feature(aligned)
                    person_name = (
                        img_path.parent.name if img_path.parent != base_dir else img_path.stem
                    )
                    self._reference_features.append((person_name, feat))

    def _detect_face_with_tilt_retry(self, crop_bgr: np.ndarray) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Detect a face upright, or retry at +/-15 deg roll for angled cameras."""
        h, w = crop_bgr.shape[:2]
        for angle in (0, -15, 15):
            if angle == 0:
                test_img = crop_bgr
            else:
                mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
                test_img = cv2.warpAffine(crop_bgr, mat, (w, h))
            self.detector.setInputSize((w, h))
            _, faces = self.detector.detect(test_img)
            if faces is not None and len(faces) > 0:
                return test_img, faces[0]
        return None, None

    def recognize_in_crop(
        self, person_crop_bgr: np.ndarray
    ) -> tuple[Optional[str], float, Optional[np.ndarray]]:
        """Detect and match a face inside a person crop. Returns (name, score, face_crop)."""
        if (
            person_crop_bgr.size == 0
            or self.detector is None
            or self.recognizer is None
        ):
            return None, 0.0, None

        h, w = person_crop_bgr.shape[:2]
        if w < 40 or h < 40:
            return None, 0.0, None

        matched_img, face_box = self._detect_face_with_tilt_retry(person_crop_bgr)
        if matched_img is None or face_box is None:
            return None, 0.0, None

        fx, fy, fw, fh = [int(v) for v in face_box[:4]]
        face_det_conf = float(face_box[-1]) if len(face_box) > 4 else 1.0
        if face_det_conf < 0.78 or fw < 48 or fh < 48:
            return None, 0.0, None

        face_crop = matched_img[max(0, fy) : max(0, fy + fh), max(0, fx) : max(0, fx + fw)]
        if face_crop.size == 0:
            return None, 0.0, None

        blur_val = float(cv2.Laplacian(cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
        if blur_val < 25.0:
            return None, 0.0, face_crop

        if not self._reference_features:
            return None, 0.0, face_crop

        aligned = self.recognizer.alignCrop(matched_img, face_box)
        feat = self.recognizer.feature(aligned)

        scores_by_person: dict[str, float] = {}
        for name, ref_feat in self._reference_features:
            score = float(
                self.recognizer.match(
                    feat, ref_feat, cv2.FaceRecognizerSF_FR_COSINE
                )
            )
            if score > scores_by_person.get(name, 0.0):
                scores_by_person[name] = score

        ranked = sorted(scores_by_person.items(), key=lambda kv: kv[1], reverse=True)
        if not ranked:
            return None, 0.0, face_crop
        best_name, best_score = ranked[0]
        second_score = ranked[1][1] if len(ranked) > 1 else 0.0

        if best_score >= self.similarity_threshold and (len(ranked) == 1 or (best_score - second_score) >= 0.05):
            return best_name, best_score, face_crop
        return None, best_score, face_crop


def analyze_vehicle_with_vlm(
    crop_bgr: np.ndarray,
    provider: str,
    api_key: str,
    base_url: str = "",
) -> Optional[dict[str, str]]:
    """
    Optional Vision API call (Gemini Flash or OpenAI-compatible) to identify
    exact Indian vehicle make/model, color, and plate text.
    Returns None on missing key, rate limit, or error so caller falls back locally.
    """
    if not api_key.strip() or crop_bgr.size == 0:
        return None

    ok, buf = cv2.imencode(".jpg", crop_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        return None
    b64_img = base64.b64encode(buf.tobytes()).decode("utf-8")

    prompt = (
        "Identify this Indian vehicle. Reply ONLY with compact JSON: "
        '{"make_model": "...", "color": "...", "plate_number": "..."}. '
        "Use empty string if plate is unreadable."
    )

    try:
        if provider == "Gemini Flash":
            url = (
                "https://generativelanguage.googleapis.com/v1beta/models/"
                f"gemini-2.0-flash:generateContent?key={api_key.strip()}"
            )
            payload = {
                "contents": [
                    {
                        "parts": [
                            {"text": prompt},
                            {"inline_data": {"mime_type": "image/jpeg", "data": b64_img}},
                        ]
                    }
                ]
            }
            resp = requests.post(url, json=payload, timeout=10)
            if not resp.ok:
                return None
            text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
        else:
            endpoint = (base_url.strip() or "https://api.groq.com/openai/v1").rstrip("/") + "/chat/completions"
            headers = {"Authorization": f"Bearer {api_key.strip()}"}
            payload = {
                "model": "llama-3.2-11b-vision-preview",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}},
                        ],
                    }
                ],
                "max_tokens": 120,
            }
            resp = requests.post(endpoint, headers=headers, json=payload, timeout=10)
            if not resp.ok:
                return None
            text = resp.json()["choices"][0]["message"]["content"]

        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            return json.loads(match.group(0))
    except Exception:
        return None
    return None


def estimate_dominant_color(
    frame_bgr: np.ndarray, bbox: tuple[int, int, int, int]
) -> str:
    """Estimate the dominant exterior color of a vehicle inside its bounding box."""
    x1, y1, x2, y2 = bbox
    h, w = frame_bgr.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)

    if x2 <= x1 or y2 <= y1:
        return "Unknown"

    # Inner-lower vehicle body region (middle 50% width, lower-middle 45% height)
    bw, bh = x2 - x1, y2 - y1
    cx1 = x1 + int(bw * 0.25)
    cx2 = x2 - int(bw * 0.25)
    cy1 = y1 + int(bh * 0.35)
    cy2 = y1 + int(bh * 0.80)
    crop = frame_bgr[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        crop = frame_bgr[y1:y2, x1:x2]

    small = cv2.resize(crop, (32, 32), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    med_h, med_s, med_v = np.median(hsv.reshape(-1, 3), axis=0)

    if med_v < 65:
        return "Black"
    if med_s < 45:
        if med_v > 180:
            return "White"
        if med_v >= 130:
            return "Silver"
        return "Gray"
    if med_s < 75 or med_v < 75:
        return "Gray"

    if med_h < 10 or med_h >= 170:
        return "Red"
    if med_h < 22:
        return "Orange"
    if med_h < 35:
        return "Yellow"
    if med_h < 85:
        return "Green"
    if med_h < 130:
        return "Blue"
    return "Purple"


def estimate_upper_body_color(
    frame_bgr: np.ndarray, bbox: tuple[int, int, int, int]
) -> str:
    """Estimate dominant upper-body clothing color for a detected person."""
    x1, y1, x2, y2 = bbox
    h = max(1, y2 - y1)
    upper_box = (x1, y1 + int(h * 0.22), x2, y1 + int(h * 0.58))
    return estimate_dominant_color(frame_bgr, upper_box)


def check_frame_tamper(frame_bgr: np.ndarray) -> Optional[str]:
    """Detect camera blackout, lens obstruction, or severe blur."""
    if frame_bgr.size == 0:
        return "Camera Tamper / No Signal"
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    mean_brightness = float(np.mean(gray))
    if mean_brightness < 18.0:
        return "Camera Tamper / Blackout"
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if lap_var < 18.0:
        return "Camera Tamper / Severe Blur or Obstruction"
    return None


def clean_plate_text(raw_text: str) -> str:
    """Clean raw OCR output and apply Indian plate positional 0/O and 8/B fixes."""
    cleaned = re.sub(r"[^A-Z0-9]", "", raw_text.upper())
    if len(cleaned) >= 8:
        chars = list(cleaned)
        # First 2 chars are state letters
        for i in (0, 1):
            if chars[i] == "0":
                chars[i] = "O"
            elif chars[i] == "8":
                chars[i] = "B"
        # Last 4 chars are digits
        for i in range(len(chars) - 4, len(chars)):
            if chars[i] == "O":
                chars[i] = "0"
            elif chars[i] == "B":
                chars[i] = "8"
        cleaned = "".join(chars)
    return cleaned


def is_valid_indian_plate(plate_text: str) -> bool:
    """Check if cleaned text matches standard Indian number plate format."""
    return bool(INDIAN_PLATE_REGEX.match(plate_text))


class VehicleDetector:
    """
    CPU-friendly multi-vehicle, multi-plate, and person surveillance detector.
    """

    def __init__(
        self,
        model_path: str = "yolo11n.pt",
        conf_threshold: float = 0.45,
        no_plate_threshold: int = 5,
        ocr_interval: int = 5,
        max_width: int = 640,
    ) -> None:
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.no_plate_threshold = no_plate_threshold
        self.ocr_interval = ocr_interval
        self.max_width = max_width

        try:
            self.ocr = PaddleOCR(
                lang="en", use_textline_orientation=False, enable_mkldnn=False
            )
        except TypeError:
            self.ocr = PaddleOCR(lang="en", use_textline_orientation=False)

        self.face_recognizer = FaceRecognizer()
        self.no_plate_counters: dict[int, int] = {}
        self.plate_cache: dict[int, tuple[Optional[str], bool]] = {}
        self.ocr_frame_counters: dict[int, int] = {}
        self.vlm_cache: dict[int, dict[str, str]] = {}
        self._last_vlm_call_ts: float = 0.0
        self.vlm_cooldown_sec: float = 5.0
        self.vlm_quota_exhausted: bool = False
        self.track_first_seen: dict[int, float] = {}
        self.face_votes: dict[int, list[tuple[Optional[str], float]]] = {}
        self.log_cooldowns: dict[str, float] = {}
        self.last_tamper_alert: Optional[str] = None

    def should_log_event(self, event_key: str, cooldown_sec: float = 15.0) -> bool:
        """Prevent duplicate spam rows in SQLite for the same tracked event."""
        now = time.time()
        last = self.log_cooldowns.get(event_key, 0.0)
        if now - last >= cooldown_sec:
            self.log_cooldowns[event_key] = now
            return True
        return False

    @staticmethod
    def _refine_plate_roi(lower_crop: np.ndarray) -> np.ndarray:
        """
        Use contour aspect-ratio filtering to isolate a rectangular plate region
        inside the lower vehicle crop, falling back to lower_crop if none found.
        """
        gray = cv2.cvtColor(lower_crop, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 80, 200)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        ch, cw = lower_crop.shape[:2]

        best_rect = None
        best_area = 0
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if h == 0 or w < 45 or h < 14:
                continue
            aspect = w / float(h)
            area = w * h
            if 1.8 <= aspect <= 6.0 and area > best_area and area < (cw * ch * 0.6):
                best_area = area
                best_rect = (x, y, w, h)

        if best_rect is not None:
            x, y, w, h = best_rect
            pad_x, pad_y = int(w * 0.1), int(h * 0.2)
            return lower_crop[
                max(0, y - pad_y) : min(ch, y + h + pad_y),
                max(0, x - pad_x) : min(cw, x + w + pad_x),
            ]
        return lower_crop

    def _read_plates_from_crop(
        self, vehicle_crop: np.ndarray, offset_x: int = 0, offset_y: int = 0
    ) -> list[PlateCandidate]:
        """Run PaddleOCR on refined plate ROI and enforce >=6 chars & >=0.70 conf."""
        if vehicle_crop.size == 0:
            return []

        h, w = vehicle_crop.shape[:2]
        y_start = int(h * 0.45)
        lower_crop = vehicle_crop[y_start:, :]
        if lower_crop.size == 0:
            y_start = 0
            lower_crop = vehicle_crop

        roi = self._refine_plate_roi(lower_crop)
        # Upscale 2x and normalize contrast for sharper Indian plate OCR
        roi_up = cv2.resize(roi, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        lab = cv2.cvtColor(roi_up, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_ch = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(l_ch)
        roi_proc = cv2.cvtColor(cv2.merge((l_ch, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
        results = self.ocr.predict(roi_proc)
        candidates: list[PlateCandidate] = []

        for res in results:
            texts = res.get("rec_texts", []) if isinstance(res, dict) else getattr(res, "rec_texts", [])
            scores = res.get("rec_scores", []) if isinstance(res, dict) else getattr(res, "rec_scores", [])
            for idx, text in enumerate(texts):
                conf = float(scores[idx]) if idx < len(scores) else 0.0
                if conf < 0.70:
                    continue
                cleaned = clean_plate_text(str(text))
                if len(cleaned) < 6:
                    continue
                candidates.append(
                    PlateCandidate(
                        bbox=(offset_x, offset_y + y_start, offset_x + w, offset_y + h),
                        crop=roi,
                        ocr_text=cleaned,
                        confidence=conf,
                        is_valid_format=is_valid_indian_plate(cleaned),
                    )
                )
        return candidates

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        draw: bool = True,
        show_person_boxes: bool = False,
        surveillance_mode: str = "Vehicles + Persons",
        engine_mode: str = "Free Unlimited (100% Local)",
        vlm_provider: str = "Gemini Flash",
        vlm_api_key: str = "",
        vlm_base_url: str = "",
        location_label: str = "",
        loiter_threshold_sec: float = 60.0,
        op_start_hour: int = 0,
        op_end_hour: int = 24,
        zone_coords: str = "",
        **kwargs: Any,
    ) -> tuple[np.ndarray, list[DetectionResult], list[PlateCandidate]]:
        """
        Detect and track vehicles/persons on a downscaled copy for speed,
        then draw clean boxes on the crisp full-resolution display frame.
        """
        orig_h, orig_w = frame_bgr.shape[:2]
        scale = 1.0
        infer_frame = frame_bgr
        if orig_w > self.max_width:
            scale = self.max_width / float(orig_w)
            infer_frame = cv2.resize(
                frame_bgr, (self.max_width, int(orig_h * scale)), interpolation=cv2.INTER_AREA
            )

        inv_scale = 1.0 / scale
        output_frame = frame_bgr.copy() if draw else frame_bgr
        if draw:
            ts_str = time.strftime("%Y-%m-%d %H:%M:%S")
            watermark = f"{ts_str} | {location_label}" if location_label else ts_str
            cv2.rectangle(output_frame, (8, 8), (16 + len(watermark) * 10, 36), (0, 0, 0), -1)
            cv2.putText(
                output_frame,
                watermark,
                (14, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
            )
        detections: list[DetectionResult] = []
        all_plates: list[PlateCandidate] = []

        if surveillance_mode == "Vehicles Only":
            classes = [2, 3, 5, 7]
        elif surveillance_mode == "Person Surveillance Only":
            classes = [0]
        else:
            classes = [0, 2, 3, 5, 7]

        results = self.model.track(
            infer_frame,
            persist=True,
            classes=classes,
            conf=self.conf_threshold,
            device="cpu",
            verbose=False,
        )

        self.last_tamper_alert = check_frame_tamper(infer_frame)
        if draw and self.last_tamper_alert:
            cv2.putText(
                output_frame,
                f"ALERT: {self.last_tamper_alert}",
                (14, 64),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2,
            )

        if not results or results[0].boxes is None:
            return output_frame, detections, all_plates

        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            label = TARGET_CLASSES.get(cls_id, "unknown")
            conf = float(box.conf[0])
            ix1, iy1, ix2, iy2 = map(int, box.xyxy[0].tolist())
            x1, y1 = int(ix1 * inv_scale), int(iy1 * inv_scale)
            x2, y2 = int(ix2 * inv_scale), int(iy2 * inv_scale)
            track_id = int(box.id[0]) if box.id is not None else None

            color: Optional[str] = None
            plate_text: Optional[str] = None
            plate_valid = False
            no_plate_frames = 0
            no_plate_alert = False
            person_name: Optional[str] = None
            face_score = 0.0
            vlm_desc: Optional[str] = None

            crop_full = frame_bgr[max(0, y1) : max(0, y2), max(0, x1) : max(0, x2)]

            if label in ("car", "motorcycle", "bus", "truck"):
                color = estimate_dominant_color(frame_bgr, (x1, y1, x2, y2))
                box_w, box_h = ix2 - ix1, iy2 - iy1

                if box_w >= 120 and box_h >= 90:
                    run_ocr = (
                        track_id is None
                        or self.ocr_frame_counters.get(track_id, 0) % self.ocr_interval == 0
                        or track_id not in self.plate_cache
                    )
                    if track_id is not None:
                        self.ocr_frame_counters[track_id] = (
                            self.ocr_frame_counters.get(track_id, 0) + 1
                        )

                    if run_ocr:
                        if (
                            engine_mode.startswith("Strong AI")
                            and vlm_api_key.strip()
                            and not self.vlm_quota_exhausted
                        ):
                            if track_id is not None and track_id in self.vlm_cache:
                                vlm_res = self.vlm_cache[track_id]
                            elif (time.time() - self._last_vlm_call_ts) >= self.vlm_cooldown_sec:
                                self._last_vlm_call_ts = time.time()
                                vlm_res = analyze_vehicle_with_vlm(
                                    crop_full, vlm_provider, vlm_api_key, vlm_base_url
                                )
                                if vlm_res is None:
                                    self.vlm_quota_exhausted = True
                                elif track_id is not None:
                                    self.vlm_cache[track_id] = vlm_res
                            else:
                                vlm_res = None

                            if vlm_res:
                                vlm_desc = vlm_res.get("make_model") or None
                                if vlm_res.get("color"):
                                    color = vlm_res["color"]
                                vlm_plate = clean_plate_text(vlm_res.get("plate_number", ""))
                                if len(vlm_plate) >= 6:
                                    plate_text = vlm_plate
                                    plate_valid = is_valid_indian_plate(vlm_plate)

                        if plate_text is None:
                            found_plates = self._read_plates_from_crop(crop_full, x1, y1)
                            for p in found_plates:
                                p.matched_track_id = track_id
                            all_plates.extend(found_plates)
                            valid_plates = [p for p in found_plates if p.is_valid_format]
                            best_plate = (
                                max(valid_plates, key=lambda p: p.confidence)
                                if valid_plates
                                else (max(found_plates, key=lambda p: p.confidence) if found_plates else None)
                            )
                            if best_plate is not None:
                                plate_text = best_plate.ocr_text
                                plate_valid = best_plate.is_valid_format

                        if track_id is not None:
                            self.plate_cache[track_id] = (plate_text, plate_valid)
                    elif track_id is not None:
                        plate_text, plate_valid = self.plate_cache[track_id]
                elif track_id is not None and track_id in self.plate_cache:
                    plate_text, plate_valid = self.plate_cache[track_id]

                if track_id is not None:
                    if plate_valid:
                        self.no_plate_counters[track_id] = 0
                    else:
                        self.no_plate_counters[track_id] = (
                            self.no_plate_counters.get(track_id, 0) + 1
                        )
                    no_plate_frames = self.no_plate_counters[track_id]
                    no_plate_alert = no_plate_frames >= self.no_plate_threshold

            elif label == "person" and surveillance_mode != "Vehicles Only":
                raw_name, raw_score, face_crop = self.face_recognizer.recognize_in_crop(crop_full)
                if track_id is not None:
                    votes = self.face_votes.setdefault(track_id, [])
                    votes.append((raw_name, raw_score))
                    if len(votes) > 7:
                        votes.pop(0)
                    known_votes = [(n, s) for n, s in votes if n is not None]
                    if len(known_votes) >= 3:
                        best_voted = max(set(n for n, _ in known_votes), key=lambda x: sum(1 for n, _ in known_votes if n == x))
                        vote_count = sum(1 for n, _ in known_votes if n == best_voted)
                        if vote_count >= 3:
                            avg_s = sum(s for n, s in known_votes if n == best_voted) / vote_count
                            person_name, face_score = best_voted, avg_s
                else:
                    person_name, face_score = raw_name, raw_score
            else:
                face_crop = None

            upper_color = estimate_upper_body_color(frame_bgr, (x1, y1, x2, y2)) if label == "person" else ""
            now_ts = time.time()
            duration_sec = 0.0
            if track_id is not None:
                first_seen = self.track_first_seen.setdefault(track_id, now_ts)
                duration_sec = now_ts - first_seen

            # Evaluate suspicious activity rules
            observed_activity = "Normal Entry"
            severity = "Low"
            cur_hour = datetime.now().hour
            in_after_hours = False
            if op_start_hour <= op_end_hour:
                if not (op_start_hour <= cur_hour < op_end_hour):
                    in_after_hours = True
            else:
                if op_end_hour <= cur_hour < op_start_hour:
                    in_after_hours = True

            in_zone = False
            if zone_coords.strip():
                try:
                    zx1, zy1, zx2, zy2 = [float(p.strip()) / 100.0 for p in zone_coords.split(",")]
                    cx = ((x1 + x2) / 2.0) / max(1, orig_w)
                    cy = ((y1 + y2) / 2.0) / max(1, orig_h)
                    if zx1 <= cx <= zx2 and zy1 <= cy <= zy2:
                        in_zone = True
                except Exception:
                    pass

            if in_zone:
                observed_activity = "Restricted Zone Entry"
                severity = "High"
            elif in_after_hours:
                observed_activity = "After-Hours Entry"
                severity = "High"
            elif duration_sec >= loiter_threshold_sec:
                observed_activity = "Loitering (60s+)"
                severity = "Medium"

            det = DetectionResult(
                track_id=track_id,
                label=label,
                confidence=conf,
                bbox=(x1, y1, x2, y2),
                color=color,
                plate_text=plate_text,
                plate_valid=plate_valid,
                no_plate_frames=no_plate_frames,
                no_plate_alert=no_plate_alert,
                person_name=person_name,
                face_score=face_score,
                vlm_description=vlm_desc,
                upper_body_color=upper_color,
                face_crop=face_crop if label == "person" else None,
                observed_activity=observed_activity,
                duration_sec=duration_sec,
                severity=severity,
            )
            detections.append(det)

            should_draw = draw and (
                label in ("car", "motorcycle", "bus", "truck")
                or show_person_boxes
                or person_name is not None
                or severity != "Low"
            )
            if should_draw:
                is_alert = no_plate_alert or (person_name is not None) or (severity != "Low")
                box_color = (0, 0, 255) if is_alert else (0, 200, 0)
                cv2.rectangle(output_frame, (x1, y1), (x2, y2), box_color, 2)
                if label == "person":
                    tag = f"{person_name or f'Unknown #{track_id or 0}'}"
                    if upper_color:
                        tag += f" [{upper_color}]"
                    if observed_activity != "Normal Entry":
                        tag += f" [{observed_activity}]"
                else:
                    tag = f"{vlm_desc or label}"
                    if track_id is not None:
                        tag += f" #{track_id}"
                    if color:
                        tag += f" [{color}]"
                    if plate_text:
                        tag += f" {plate_text}"
                    if no_plate_alert:
                        tag += " [NO_PLATE]"
                cv2.putText(
                    output_frame,
                    tag,
                    (x1, max(24, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    box_color,
                    2,
                )

        # Cross-link persons with nearby vehicles in the same frame
        vehicles = [d for d in detections if d.label in ("car", "motorcycle", "bus", "truck")]
        persons = [d for d in detections if d.label == "person"]
        max_link_dist = max(160.0, orig_w * 0.35)
        for p in persons:
            px = (p.bbox[0] + p.bbox[2]) / 2.0
            py = (p.bbox[1] + p.bbox[3]) / 2.0
            best_v = None
            best_dist = max_link_dist
            for v in vehicles:
                vx = (v.bbox[0] + v.bbox[2]) / 2.0
                vy = (v.bbox[1] + v.bbox[3]) / 2.0
                dist = float(np.hypot(px - vx, py - vy))
                if dist <= best_dist:
                    best_dist = dist
                    best_v = v
            if best_v is not None:
                p.arrival_mode = f"With {best_v.label.title()}"
                if p.duration_sec >= loiter_threshold_sec:
                    p.observed_activity = "Prolonged Presence Near Vehicle"
                p.linked_vehicle = {
                    "vehicle_type": best_v.label,
                    "color": best_v.color or "",
                    "plate_number": best_v.plate_text or "Unreadable / None",
                    "description": best_v.vlm_description or f"{best_v.color or ''} {best_v.label}".strip(),
                }

        return output_frame, detections, all_plates


def scan_cctv_video(
    video_path: Union[str, Path],
    detector: VehicleDetector,
    frame_step: int = 15,
    start_dt: Optional[datetime] = None,
    location_label: str = "CCTV Recording",
) -> list[dict[str, Any]]:
    """
    Scan a recorded .mp4 CCTV video with frame skipping on CPU and extract
    timestamped Known/Unknown person, vehicle, and activity events.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    events: list[dict[str, Any]] = []
    seen_buckets: set[tuple[int, str]] = set()
    frame_idx = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            if frame_idx % max(1, frame_step) == 0:
                offset_sec = int(frame_idx / fps)
                hhmmss = str(timedelta(seconds=offset_sec)).zfill(8)
                real_ts = (
                    (start_dt + timedelta(seconds=offset_sec)).strftime("%Y-%m-%d %H:%M:%S")
                    if start_dt
                    else hhmmss
                )
                annotated, detections, _ = detector.process_frame(
                    frame,
                    draw=True,
                    show_person_boxes=True,
                    location_label=f"{location_label} @ {hhmmss}",
                )
                for det in detections:
                    bucket = (offset_sec // 5, f"{det.label}_{det.track_id}_{det.person_name or det.plate_text or ''}")
                    if bucket in seen_buckets:
                        continue
                    seen_buckets.add(bucket)
                    if det.label == "person":
                        label = det.person_name or f"Unknown Person #{det.track_id or 0}"
                        attrs = f"Upper Body: {det.upper_body_color or 'N/A'} | {det.arrival_mode}"
                        linked = (
                            f"{det.linked_vehicle['description']} ({det.linked_vehicle['plate_number']})"
                            if det.linked_vehicle
                            else "None"
                        )
                    else:
                        label = det.vlm_description or f"{det.color or ''} {det.label}".strip()
                        attrs = f"Plate: {det.plate_text or 'Unreadable / None'}"
                        linked = label
                    events.append(
                        {
                            "offset_seconds": offset_sec,
                            "hhmmss": hhmmss,
                            "real_timestamp": real_ts,
                            "entity_label": label,
                            "activity": det.observed_activity,
                            "attributes": attrs,
                            "linked_vehicle": linked,
                            "annotated_frame": annotated,
                        }
                    )
            frame_idx += 1
    finally:
        cap.release()
    return events

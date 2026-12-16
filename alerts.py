"""
alerts.py — Rolling pre/post-alert video clip recorder and optional Telegram alerts.

Provides:
- AlertClipRecorder: Keeps a rolling 5-second pre-alert frame buffer
  (collections.deque) and records 5 seconds post-alert into saved_clips/*.mp4.
- send_telegram_alert: Optional Telegram Bot sender reading
  TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID from environment variables or a
  config file, failing gracefully if unconfigured.
"""

from __future__ import annotations

import json
import os
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Optional, Union

import cv2
import numpy as np
import requests


class AlertClipRecorder:
    """
    Records 5 seconds before and 5 seconds after an alert fires, saving a
    compressed .mp4 clip into saved_clips/.
    """

    def __init__(
        self,
        output_dir: Union[str, Path] = "saved_clips",
        fps: float = 10.0,
        buffer_seconds: int = 5,
    ) -> None:
        self.output_dir = Path(output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.fps = max(1.0, float(fps))
        self.max_frames = max(1, int(self.fps * buffer_seconds))
        self.last_codec_note: str = ""

        # Rolling pre-alert buffer automatically drops frames older than 5s
        self._pre_buffer: deque[np.ndarray] = deque(maxlen=self.max_frames)
        self._recording_frames: list[np.ndarray] = []
        self._post_frames_remaining: int = 0
        self._active_alert_label: Optional[str] = None

    def update(self, frame_bgr: np.ndarray) -> Optional[Path]:
        """
        Feed the current frame into the recorder.

        Returns:
            Path to the saved .mp4 clip once post-alert recording finishes, else None.
        """
        frame_copy = frame_bgr.copy()

        if self._post_frames_remaining > 0:
            self._recording_frames.append(frame_copy)
            self._post_frames_remaining -= 1
            if self._post_frames_remaining == 0:
                return self._save_clip()
        else:
            self._pre_buffer.append(frame_copy)

        return None

    def trigger_alert(self, alert_label: str) -> None:
        """
        Start recording a 10-second clip (5s pre-alert + 5s post-alert).
        If already recording an alert, ignores overlapping triggers.
        """
        if self._post_frames_remaining > 0:
            return

        self._active_alert_label = alert_label
        self._recording_frames = list(self._pre_buffer)
        self._post_frames_remaining = self.max_frames

    def flush(self) -> Optional[Path]:
        """Flush any in-progress alert recording when monitoring stops."""
        if self._post_frames_remaining > 0 and self._recording_frames:
            self._post_frames_remaining = 0
            return self._save_clip()
        return None

    def _save_clip(self) -> Optional[Path]:
        """Write buffered pre+post frames to a compressed .mp4 file."""
        if not self._recording_frames:
            return None

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_label = "".join(
            c if c.isalnum() or c in ("-", "_") else "_"
            for c in (self._active_alert_label or "ALERT")
        )
        clip_path = (self.output_dir / f"alert_{ts}_{safe_label}.mp4").resolve()

        h, w = self._recording_frames[0].shape[:2]
        writer = None
        for codec in ("avc1", "H264", "mp4v"):
            fourcc = cv2.VideoWriter_fourcc(*codec)
            candidate = cv2.VideoWriter(str(clip_path), fourcc, self.fps, (w, h))
            if candidate.isOpened():
                writer = candidate
                self.last_codec_note = "" if codec != "mp4v" else "Saved with mp4v codec fallback."
                break
            candidate.release()

        if writer is None:
            self._recording_frames.clear()
            self._active_alert_label = None
            return None

        for frame in self._recording_frames:
            writer.write(frame)
        writer.release()

        self._recording_frames.clear()
        self._active_alert_label = None
        if clip_path.exists() and clip_path.stat().st_size > 0:
            return clip_path
        return None


def save_snapshot(
    frame_bgr: np.ndarray,
    label: str = "alert",
    output_dir: Union[str, Path] = "data/snapshots",
    location: str = "",
    timestamp: str = "",
) -> str:
    """Save a compressed JPEG snapshot stamped with timestamp & location."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    ts_file = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    safe = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in label)
    snap_path = out / f"{ts_file}_{safe}.jpg"
    img = frame_bgr.copy()
    stamp = f"{timestamp or datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    if location:
        stamp += f" | {location}"
    cv2.putText(img, stamp, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
    cv2.imwrite(str(snap_path), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return str(snap_path)


def save_face_crop(
    crop_bgr: np.ndarray,
    label: str = "face",
    output_dir: Union[str, Path] = "data/face_crops",
) -> str:
    """Save a cropped face/person thumbnail and return its resolved path."""
    if crop_bgr.size == 0:
        return ""
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    ts_file = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    safe = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in label)
    crop_path = out / f"{ts_file}_{safe}.jpg"
    cv2.imwrite(str(crop_path), crop_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return str(crop_path)


def cleanup_old_evidence(
    snapshots_dir: Union[str, Path] = "data/snapshots",
    clips_dir: Union[str, Path] = "saved_clips",
    max_age_days: int = 7,
    min_free_gb: float = 2.0,
) -> tuple[int, float]:
    """
    Delete snapshots/clips older than max_age_days, or oldest files if free
    disk space on C: drops below min_free_gb. Returns (deleted_count, free_gb).
    """
    import shutil
    import time

    deleted = 0
    cutoff = time.time() - (max_age_days * 86400)
    files: list[Path] = []
    for folder in (Path(snapshots_dir), Path(clips_dir)):
        if folder.exists():
            for p in folder.iterdir():
                if p.is_file():
                    if p.stat().st_mtime < cutoff:
                        p.unlink(missing_ok=True)
                        deleted += 1
                    else:
                        files.append(p)

    # Sort remaining files oldest-first and trim if free disk space is low
    files.sort(key=lambda p: p.stat().st_mtime)
    free_gb = shutil.disk_usage(".").free / (1024**3)
    while free_gb < min_free_gb and files:
        oldest = files.pop(0)
        oldest.unlink(missing_ok=True)
        deleted += 1
        free_gb = shutil.disk_usage(".").free / (1024**3)

    return deleted, free_gb


def _load_telegram_credentials(
    config_path: Union[str, Path] = "telegram_config.json",
) -> tuple[Optional[str], Optional[str]]:
    """Read TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID from env or optional JSON."""
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")

    if token and chat_id:
        return token, chat_id

    cfg = Path(config_path)
    if cfg.exists():
        try:
            data = json.loads(cfg.read_text(encoding="utf-8"))
            token = token or data.get("TELEGRAM_BOT_TOKEN")
            chat_id = chat_id or data.get("TELEGRAM_CHAT_ID")
        except Exception:
            pass

    return token, chat_id


def send_telegram_alert(
    message: str,
    video_path: Optional[Union[str, Path]] = None,
    config_path: Union[str, Path] = "telegram_config.json",
) -> bool:
    """
    Send an alert message (and optional .mp4 clip) via Telegram Bot API.

    Returns True if sent successfully, False if unconfigured or on error.
    Never raises an exception so the main app never crashes.
    """
    token, chat_id = _load_telegram_credentials(config_path)
    if not token or not chat_id:
        return False

    base_url = f"https://api.telegram.org/bot{token}"
    try:
        resp = requests.post(
            f"{base_url}/sendMessage",
            data={"chat_id": chat_id, "text": message},
            timeout=10,
        )
        if not resp.ok:
            return False

        if video_path is not None and Path(video_path).exists():
            with open(video_path, "rb") as video_file:
                requests.post(
                    f"{base_url}/sendVideo",
                    data={"chat_id": chat_id, "caption": message},
                    files={"video": video_file},
                    timeout=30,
                )
        return True
    except Exception:
        return False

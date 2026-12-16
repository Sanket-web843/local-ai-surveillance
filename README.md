# Surveillance (`vehicle-guard-mvp`)

A lightweight, CPU-friendly Python computer vision & NVR surveillance dashboard for Windows.

## Features
- **Multi-Camera Live Monitoring:** Supports USB webcams (`0`, `1`), smartphone IP/USB streams, RTSP CCTV/NVR channels, and local `.mp4` test videos with auto-reconnect.
- **Vehicle & Plate Surveillance:** Ultralytics YOLO (`yolo11n.pt`) + PaddleOCR with Indian plate validation, dominant color estimation, and multi-photo visual matching.
- **Person Surveillance:** OpenCV YuNet + SFace face detection/recognition with multi-frame voting and upper-body attribute logging.
- **CCTV Footage Review:** Scan recorded `.mp4` files into a clickable timestamped timeline with hover thumbnail previews.
- **Role-Based Access:** Local SQLite (`data/surveillance.db`) authentication with `System Administrator` and `Field Operator` isolation.

## Quick Start (Windows)
```powershell
python -m venv venv
venv\Scripts\pip.exe install -r requirements.txt
venv\Scripts\streamlit.exe run app.py --server.address 127.0.0.1
```

## Security Notes
- Never commit `data/surveillance.db`, `data/persons/`, `data/snapshots/`, `saved_clips/`, `telegram_config.json`, or `.streamlit/secrets.toml` (all excluded in `.gitignore`).

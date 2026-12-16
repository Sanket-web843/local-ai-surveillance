# AGENTS.md — Instructions for AI Agents

Welcome to `vehicle-guard-mvp`, a low-cost Python computer vision MVP for vehicle and watchlist monitoring.

## Core Guidelines for All Future Agents

1. **Keep Code Modular**:
   - Break functionality into small, single-purpose modules and functions (e.g., separate modules for video capture, detection, OCR, watchlist matching, and the Streamlit UI).
   - Avoid monolithic scripts.

2. **Well-Commented for a Beginner**:
   - Write clear, concise docstrings for every module, class, and function.
   - Add inline comments explaining *why* non-obvious steps are taken, in plain, beginner-friendly language.

3. **CPU-Friendly on Windows**:
   - Target CPU execution on Windows (no CUDA/GPU assumptions).
   - Use lightweight models, frame skipping, and efficient resizing where appropriate so the app runs smoothly on standard laptops.
   - Use `pathlib.Path` or `os.path` for cross-platform/Windows-safe file paths.

4. **Strictly Within This Project Workspace**:
   - Read and write files **only** inside `c:\Users\HP\Desktop\vehicle-guard-mvp` (the project root).
   - Do not modify system-wide Python environments or files outside this workspace.
   - Always use the project's virtual environment (`venv`) when running Python commands or installing packages.

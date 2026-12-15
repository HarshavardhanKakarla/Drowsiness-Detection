---
title: Drowsiness Detection
emoji: 🚗
colorFrom: gray
colorTo: slate
sdk: docker
app_port: 7860
---

# Drowsiness Detection

A Python computer-vision project that estimates eye and mouth movement from facial landmarks to flag possible drowsiness and yawning. It includes a responsive **Flask** web interface for live browser webcam and image uploads (ready for free deployment on Render), a standalone OpenCV webcam application, and tools for reviewing saved session data.

## Features

- Detects facial landmarks with MediaPipe Face Mesh and calculates Eye Aspect Ratio (EAR) and Mouth Aspect Ratio (MAR).
- Uses recent metric values and consecutive-frame thresholds to reduce reactions to brief changes.
- **Flask Web App (`app.py`)**:
  - **Live Webcam** mode using browser `getUserMedia` (HTTPS/localhost) with optional server-drawn landmark overlay and browser-side Web Audio API alerts.
  - **Image Upload** mode for analyzing PNG/JPG images.
  - Adjustable EAR, MAR, and consecutive-frame thresholds with live blink, yawn, and drowsiness event counters.
  - Shares a single `MediaPipe FaceMesh` instance across requests with bounded per-session state to fit within Render Free's 512 MB RAM limit.
- **Standalone Desktop App (`detect_alone.py`)**: Local OpenCV webcam interface with optional `pygame` audio alerts and CSV/JSON session logging.
- Includes an analysis utility (`utils/analysis.py`) for reviewing saved session summaries, plots, and text reports.

## Architecture and data flow

```mermaid
flowchart TD
    subgraph Inputs
        WebcamBrowser[Browser webcam<br/>getUserMedia]
        ImageUpload[Uploaded image<br/>PNG / JPG]
        WebcamLocal[Local webcam]
    end

    subgraph Apps
        Web[Flask web app<br/>app.py + templates/index.html]
        Desktop[Standalone app<br/>detect_alone.py]
    end

    WebcamBrowser --> Web
    ImageUpload --> Web
    WebcamLocal --> Desktop

    Web --> Detector[OpenCV frame handling<br/>Shared MediaPipe Face Mesh]
    Desktop --> Detector
    Detector --> Metrics[EAR and MAR<br/>smoothing and frame thresholds]
    Metrics --> WebOut[Live metrics, optional landmark overlay,<br/>and browser Web Audio alert]
    Metrics --> DesktopOut[Annotated frames and optional pygame alert]
    DesktopOut -->|saved sessions| Logs[Session CSV and JSON files<br/>logs/]
    Logs --> Analyzer[Session analysis<br/>utils/analysis.py]
    Analyzer --> Reports[Plots and text report<br/>logs/]
```

## Requirements

- Python 3.11 (`python-3.11.9` in `runtime.txt`).
- A webcam for live browser or standalone detection (browser camera access requires HTTPS in production or `localhost` locally).
- Speakers are optional; the web app uses the browser's Web Audio API, while `detect_alone.py` uses `pygame` when installed.

Python dependencies are listed in `requirements.txt` (`flask`, `gunicorn`, `mediapipe`, `opencv-python-headless`, `numpy`).

## Installation

Run these commands from the repository root:

```text
python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

```sh
# macOS or Linux
source .venv/bin/activate
```

Then install the dependencies:

```text
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run Locally

### Flask web interface

```text
python app.py
```

Open `http://127.0.0.1:5000` in your browser and choose a mode:

- **Live Webcam** — streams frames from your browser camera to `/api/process_frame`, updates EAR/MAR/counters in real time, and triggers browser audio alerts on drowsiness or yawning. Toggle **Landmark Overlay** in the sidebar to display server-annotated frames.
- **Image Upload** — upload a PNG or JPG image to inspect EAR/MAR and facial landmarks.

### Standalone webcam application

```text
python detect_alone.py
```

The application opens the default local camera. Use `q` to quit, `s` to save the current session, or `r` to reset the session totals and recorded data. On shutdown it releases the camera and saves a final session.

## Deploy Online

### Hugging Face Spaces (Recommended — 16 GB RAM Free)

This repository includes a `Dockerfile` and Hugging Face Space metadata (`sdk: docker`, `app_port: 7860`):

1. Create a new **Space** on [huggingface.co/new-space](https://huggingface.co/new-space) with **Docker** SDK and **CPU basic (free)**.
2. Push this repository to your Space's Git remote (or import it from GitHub).

### Render Free Tier

This repository also includes `render.yaml`, `Procfile`, and `.python-version` (`3.11.11`):

1. Push the repository to GitHub.
2. In the [Render Dashboard](https://dashboard.render.com/), choose **New + → Blueprint** (or **Web Service**) and connect this repository.
3. Render automatically uses:
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --threads 2 --timeout 120`
   - **Health Check Path:** `/health`

## Detection and configuration

For each detected face, the detector selects eye and mouth landmarks, calculates EAR and MAR, and averages recent measurements. Drowsiness is flagged when the smoothed EAR remains below its threshold for the configured number of consecutive frames; yawning is flagged when smoothed MAR remains above its threshold for the configured number of frames.

Default thresholds are EAR `0.30`, MAR `0.60`, `15` consecutive frames for drowsiness, and `10` for yawning. In the Flask UI, these can be adjusted live from the settings panel.

## Session data and analysis

When using the standalone app (`detect_alone.py`), session files are written to `logs/`:

- CSV files contain timestamped EAR/MAR values and drowsiness/yawn status for processed frames.
- JSON files contain a session summary, including duration, event counts, and thresholds.

Run the interactive analysis utility from the repository root:

```text
python utils/analysis.py
```

## Repository layout

```text
.
├── app.py                 # Flask web server and API endpoints
├── templates/
│   └── index.html         # Responsive web UI (Live Webcam & Image Upload)
├── detect_alone.py        # Standalone OpenCV webcam application and detector
├── detect_offline.py      # Legacy Streamlit script (requires streamlit if used)
├── config.py              # Configuration helper
├── setup.py               # Dependency/device setup and checks
├── requirements.txt       # Python dependencies for Flask + Render
├── render.yaml            # Render Blueprint configuration
├── Procfile               # Gunicorn process definition
├── runtime.txt            # Python runtime version (python-3.11.9)
├── utils/
│   └── analysis.py        # Session analysis and report generation
└── logs/                  # Session CSV/JSON files and generated reports
```

## Limitations

Detection depends on visible facial landmarks, camera placement, and lighting, and can produce incorrect results. Treat alerts as an aid rather than a substitute for rest or safe operating practices.

# CodeAlpha_VisionTrack AI

**Real-Time AI Object Detection & Smart Multi-Object Tracking**

> Powered by YOLO11 + ByteTrack · Built with Flask + OpenCV  
> CodeAlpha AI Internship — Task 4

---

## Overview

VisionTrack AI is a production-quality web application that performs real-time object detection and multi-object tracking. It looks and feels like a commercial AI product, not a homework assignment.

Key capabilities:
- **Live Webcam Detection** — stream from your camera with YOLO11 detection at 15–30 FPS
- **Image Detection** — upload any JPG/PNG and get annotated results in < 1 second
- **Video Processing** — upload MP4/AVI/MOV files and download fully annotated output
- **ByteTrack Tracking** — every detected object gets a consistent ID across frames
- **Live Object Counting** — see "Person: 3 · Car: 2 · Bottle: 5" update in real time
- **Snapshot & Recording** — capture frames or record full sessions
- **Detection History** — searchable log of every session
- **Voice Announcements** — optional offline TTS via pyttsx3
- **Dark / Light Mode** — toggle with one click

---

## Screenshots

```
┌─────────────────────────────────────────────────────────┐
│  🎯 VisionTrack AI        [Webcam] [Image] [Video] [History]  │
├────────────────────────────────────┬────────────────────┤
│                                    │  FPS    Inf   Objs │
│  ┌──────────────────────────────┐  │  24.1   38ms    5  │
│  │                              │  ├────────────────────┤
│  │   [Live Webcam Stream]       │  │  Confidence: 40%   │
│  │   Person 96%  ID:3           │  ├────────────────────┤
│  │   Car 89%     ID:7           │  │  Object Counter    │
│  │                              │  │  Person ████ 3     │
│  └──────────────────────────────┘  │  Car    ██   1     │
│  [Start] [Stop] [Pause] [Snapshot] │  Bottle █    1     │
└────────────────────────────────────┴────────────────────┘
```

---

## Technology Stack

| Layer       | Technology                     |
|-------------|-------------------------------|
| AI Model    | Ultralytics YOLO11 / YOLOv8n  |
| Tracking    | ByteTrack (via Ultralytics)    |
| Backend     | Python 3.10+ · Flask 3.0      |
| Vision      | OpenCV 4.10                   |
| Frontend    | HTML5 · CSS3 · Vanilla JS     |
| Voice       | pyttsx3 (offline TTS)         |
| Deploy      | Gunicorn · Render             |

---

## Detected Object Classes (80 COCO Classes)

Person, Car, Bus, Truck, Motorcycle, Bicycle, Dog, Cat, Chair, Bottle, Laptop, Cell Phone, Bird, Horse, Cow, Traffic Light, Stop Sign, Backpack, Umbrella, Handbag, Tie, Suitcase, Frisbee, Skis, Snowboard, Sports Ball, Kite, Baseball Bat, Skateboard, Surfboard, Tennis Racket, Boat, and more.

---

## Installation

### Prerequisites
- Python 3.10 or higher
- pip
- A webcam (for live detection)
- ~100 MB disk space (YOLO model download on first run)

### Setup

```bash
# 1. Clone or download the project
git clone https://github.com/yourusername/visiontrack-ai.git
cd VisionTrackAI

# 2. Create a virtual environment (recommended)
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the app
python app.py
```

Open your browser at: **http://localhost:5000**

> On the **first run**, YOLO11n weights (~6 MB) will be downloaded automatically.

---

## How to Use

### Webcam Detection

1. Click the **Webcam** tab in the navigation bar
2. Click **Start Webcam**
3. Point your camera at objects
4. Watch detections appear with labels, confidence, and tracking IDs
5. Use **Pause / Resume** to freeze the stream
6. Press **S** or click **Snapshot** to save a frame
7. Press **R** or click **Record** to start recording → **Stop Rec** to save

### Image Detection

1. Click the **Image** tab
2. Drag & drop a photo, or click **Browse Files**
3. Click **Run Detection**
4. View the annotated result side-by-side with the original
5. Click **Download Result** to save

### Video Detection

1. Click the **Video** tab
2. Upload an MP4, AVI, or MOV file
3. Click **Process Video** (processing time ≈ video duration)
4. Click **Download Result** to get the annotated video

### Confidence Threshold

Use the slider in the right panel (10% – 90%) to adjust how strict detections are. Lower = more detections (including uncertain ones). Higher = fewer but more confident detections.

---

## Keyboard Shortcuts

| Key     | Action              |
|---------|---------------------|
| `Space` | Pause / Resume      |
| `S`     | Take Snapshot       |
| `R`     | Start Recording     |
| `Esc`   | Stop Detection      |

---

## API Routes

| Route                        | Method | Description                    |
|------------------------------|--------|-------------------------------|
| `/`                          | GET    | Dashboard page                |
| `/video_feed`                | GET    | MJPEG webcam stream           |
| `/start_webcam`              | POST   | Begin webcam streaming        |
| `/stop_webcam`               | POST   | End webcam streaming          |
| `/pause_webcam`              | POST   | Pause stream                  |
| `/resume_webcam`             | POST   | Resume stream                 |
| `/set_confidence`            | POST   | Update confidence threshold   |
| `/get_stats`                 | GET    | Live stats JSON               |
| `/detect_image`              | POST   | Process uploaded image        |
| `/download_image/<file>`     | GET    | Download processed image      |
| `/detect_video`              | POST   | Process uploaded video        |
| `/download_video/<file>`     | GET    | Download processed video      |
| `/take_snapshot`             | POST   | Save current frame            |
| `/download_snapshot/<file>`  | GET    | Download snapshot             |
| `/start_recording`           | POST   | Begin recording               |
| `/stop_recording`            | POST   | Stop and save recording       |
| `/get_history`               | GET    | Detection history             |
| `/clear_history`             | POST   | Clear all history             |
| `/set_voice`                 | POST   | Enable/disable voice          |

---

## Deployment on Render

VisionTrack AI supports deploying the **image and video** features on Render.
> ⚠️ Live webcam detection is not available on cloud servers (no physical camera). It works only on local machines.

### Steps

1. Push the project to GitHub
2. Go to [render.com](https://render.com) → New → Web Service
3. Connect your GitHub repo
4. Set these values:

| Setting         | Value                          |
|-----------------|-------------------------------|
| Environment     | Python 3                       |
| Build Command   | `pip install -r requirements.txt` |
| Start Command   | `gunicorn app:app --workers 2 --timeout 120` |

5. Set environment variable `PYTHON_VERSION=3.11`
6. Deploy

---

## Project Structure

```
VisionTrackAI/
│
├── app.py                  # Flask backend, all routes, detection logic
├── requirements.txt        # Python dependencies
├── README.md               # This file
├── .gitignore
│
├── templates/
│   └── index.html          # Main dashboard UI
│
├── static/
│   ├── style.css           # Glassmorphism dark/light theme
│   └── script.js           # All frontend interactions
│
├── uploads/                # Temporary uploaded files
├── outputs/                # Processed images and videos
├── snapshots/              # Saved snapshots
└── models/                 # YOLO weight cache (auto-downloaded)
```

---

## Future Improvements

- [ ] Zone-based counting (draw a line, count objects crossing it)
- [ ] Custom model support (upload your own `.pt` file)
- [ ] WebSocket for real-time stats (replace HTTP polling)
- [ ] Multi-camera support
- [ ] Export detections as CSV / JSON
- [ ] REST API with authentication for production use
- [ ] Docker container for easy deployment

---

## License

MIT License — feel free to use and modify for educational and personal projects.

---

*Built for CodeAlpha AI Internship Task 4 — Object Detection and Tracking*

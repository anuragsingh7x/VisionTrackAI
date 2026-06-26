"""
VisionTrack AI - Real-Time AI Object Detection & Smart Multi-Object Tracking
=============================================================================
Backend Flask application that handles:
- Live webcam streaming with YOLO detection
- Image upload and detection
- Video upload, processing, and download
- Object tracking with ByteTrack (via Ultralytics)
- Detection history storage
- Optional voice announcements
"""

import os
import cv2
import json
import time
import threading
import numpy as np
from datetime import datetime
from flask import (
    Flask, render_template, Response, request,
    jsonify, send_file, send_from_directory
)
from werkzeug.utils import secure_filename
from PIL import Image
import io
import base64

# ── Try to import YOLO (Ultralytics) ─────────────────────────────────────────
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("[WARNING] Ultralytics not installed. Detection will be simulated.")

# ── Try to import pyttsx3 for voice announcements ────────────────────────────
try:
    import pyttsx3
    VOICE_AVAILABLE = True
except ImportError:
    VOICE_AVAILABLE = False
    print("[INFO] pyttsx3 not installed. Voice disabled.")

# =============================================================================
# Flask App Configuration
# =============================================================================
app = Flask(__name__)
app.config['SECRET_KEY'] = 'visiontrack-ai-2024'
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500 MB upload limit

# Allowed file extensions
ALLOWED_IMAGE_EXTENSIONS = {'jpg', 'jpeg', 'png'}
ALLOWED_VIDEO_EXTENSIONS = {'mp4', 'avi', 'mov'}

# Folder paths
BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')
OUTPUT_FOLDER = os.path.join(BASE_DIR, 'outputs')
SNAPSHOT_FOLDER = os.path.join(BASE_DIR, 'snapshots')
MODEL_FOLDER  = os.path.join(BASE_DIR, 'models')

# Ensure folders exist
for folder in [UPLOAD_FOLDER, OUTPUT_FOLDER, SNAPSHOT_FOLDER, MODEL_FOLDER]:
    os.makedirs(folder, exist_ok=True)

# =============================================================================
# Global State Variables
# =============================================================================
# These variables are shared across threads (webcam + Flask routes)
state = {
    'webcam_active':    False,   # Is webcam streaming?
    'paused':           False,   # Is the stream paused?
    'confidence':       0.4,     # Detection confidence threshold (0–1)
    'voice_enabled':    False,   # Voice announcements on/off
    'fps':              0.0,     # Current frames per second
    'inference_ms':     0.0,     # Last inference time in milliseconds
    'frame_count':      0,       # Total frames processed
    'object_counts':    {},      # {class_name: count} for current frame
    'tracking_ids':     [],      # List of active tracking IDs
    'total_detections': 0,       # Total objects detected in current frame
    'current_source':   'None',  # 'Webcam', 'Image', 'Video'
    'model_name':       'YOLO11n',
    'recording':        False,   # Is recording active?
    'detection_history':[],      # List of past detection sessions
    'announced_objects': set(),  # Objects already announced (avoid repeat TTS)
}

# Thread lock to safely read/write shared state
state_lock = threading.Lock()

# Latest processed frame (JPEG bytes) to send to browser
latest_frame = None
frame_lock   = threading.Lock()

# Video writer for recording
video_writer = None
recording_path = None

# =============================================================================
# YOLO Model Loader
# =============================================================================
model = None  # Will be loaded lazily on first use

def load_model():
    """
    Load the YOLO model once and reuse it.
    Tries YOLO11n first, falls back to yolov8n if unavailable.
    """
    global model
    if model is not None:
        return model  # Already loaded

    if not YOLO_AVAILABLE:
        print("[WARNING] YOLO unavailable — running in demo mode.")
        return None

    try:
        # Try loading YOLO11 (latest as of 2024)
        model_path = os.path.join(MODEL_FOLDER, 'yolo11n.pt')
        if os.path.exists(model_path):
            model = YOLO(model_path)
            print("[INFO] Loaded YOLO11n from local cache.")
        else:
            # Download automatically
            print("[INFO] Downloading YOLO11n weights...")
            model = YOLO('yolo11n.pt')
            state['model_name'] = 'YOLO11n'
    except Exception as e:
        print(f"[INFO] YOLO11n not available ({e}), trying YOLOv8n...")
        try:
            model = YOLO('yolov8n.pt')
            state['model_name'] = 'YOLOv8n'
        except Exception as e2:
            print(f"[ERROR] Could not load any YOLO model: {e2}")
            return None

    print(f"[INFO] Model loaded: {state['model_name']}")
    return model


# =============================================================================
# Voice Announcement (pyttsx3)
# =============================================================================
voice_engine = None

def get_voice_engine():
    """Initialize and return the TTS engine (once)."""
    global voice_engine
    if voice_engine is None and VOICE_AVAILABLE:
        try:
            voice_engine = pyttsx3.init()
            voice_engine.setProperty('rate', 160)   # Speaking speed
            voice_engine.setProperty('volume', 0.9)
        except Exception as e:
            print(f"[WARNING] Voice engine init failed: {e}")
    return voice_engine


def announce(text):
    """
    Speak the given text using pyttsx3 in a background thread
    so it doesn't block the video stream.
    """
    if not state['voice_enabled'] or not VOICE_AVAILABLE:
        return

    def _speak():
        engine = get_voice_engine()
        if engine:
            try:
                engine.say(text)
                engine.runAndWait()
            except Exception:
                pass

    threading.Thread(target=_speak, daemon=True).start()


# =============================================================================
# Helper: Check Allowed File Extensions
# =============================================================================
def allowed_image(filename):
    """Return True if the filename has an allowed image extension."""
    ext = filename.rsplit('.', 1)[-1].lower() if '.' in filename else ''
    return ext in ALLOWED_IMAGE_EXTENSIONS


def allowed_video(filename):
    """Return True if the filename has an allowed video extension."""
    ext = filename.rsplit('.', 1)[-1].lower() if '.' in filename else ''
    return ext in ALLOWED_VIDEO_EXTENSIONS


# =============================================================================
# Core Detection Function
# =============================================================================
def run_detection(frame, conf_threshold=0.4):
    """
    Run YOLO detection + ByteTrack tracking on a single frame.

    Parameters:
        frame (np.ndarray): BGR image from OpenCV
        conf_threshold (float): Minimum confidence to display a detection

    Returns:
        annotated_frame (np.ndarray): Frame with bounding boxes drawn
        detections (list): List of dicts with keys: name, confidence, track_id, box
        inference_ms (float): Time taken for inference in milliseconds
    """
    m = load_model()
    detections = []

    if m is None:
        # Demo mode: draw a "No Model" banner and return
        cv2.putText(frame, "YOLO model not loaded — install ultralytics",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        return frame, detections, 0.0

    t0 = time.time()

    try:
        # Run detection + ByteTrack tracking in one call
        # persist=True tells Ultralytics to keep track IDs across frames
        results = m.track(
            frame,
            conf=conf_threshold,
            persist=True,         # ← enables ByteTrack multi-frame tracking
            tracker='bytetrack.yaml',
            verbose=False
        )
    except Exception as e:
        print(f"[ERROR] Detection failed: {e}")
        return frame, detections, 0.0

    inference_ms = (time.time() - t0) * 1000  # Convert to ms

    # ── Parse results ─────────────────────────────────────────────────────────
    annotated = frame.copy()
    result = results[0]  # We only process one frame at a time

    if result.boxes is not None:
        for box in result.boxes:
            # Extract values from tensor
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            conf  = float(box.conf[0])
            cls   = int(box.cls[0])
            name  = m.names.get(cls, f"class_{cls}")
            tid   = int(box.id[0]) if box.id is not None else -1

            if conf < conf_threshold:
                continue  # Skip low-confidence detections

            detections.append({
                'name':       name,
                'confidence': round(conf * 100, 1),
                'track_id':   tid,
                'box':        [x1, y1, x2, y2]
            })

            # ── Draw bounding box ─────────────────────────────────────────────
            # Choose a color based on class ID (consistent per class)
            color = get_class_color(cls)

            # Draw filled rectangle for label background
            label = f"{name} {conf*100:.0f}%  ID:{tid}"
            (lw, lh), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2
            )

            # Bounding box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            # Label background pill
            label_y1 = max(y1 - lh - baseline - 6, 0)
            cv2.rectangle(
                annotated,
                (x1, label_y1),
                (x1 + lw + 8, y1),
                color, -1  # Filled
            )

            # Label text
            cv2.putText(
                annotated, label,
                (x1 + 4, y1 - baseline - 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 2, cv2.LINE_AA
            )

    return annotated, detections, inference_ms


def get_class_color(class_id):
    """
    Generate a consistent BGR color for each class ID using HSV color space.
    This ensures each class always gets the same, visually distinct color.
    """
    hue = int((class_id * 37) % 180)  # Spread hues evenly
    hsv_color = np.uint8([[[hue, 220, 220]]])
    bgr_color  = cv2.cvtColor(hsv_color, cv2.COLOR_HSV2BGR)[0][0]
    return int(bgr_color[0]), int(bgr_color[1]), int(bgr_color[2])


# =============================================================================
# Update Global State After Each Frame
# =============================================================================
def update_state_from_detections(detections, fps, inference_ms, source):
    """
    After processing a frame, update the shared state dictionary
    with latest counts, FPS, tracking IDs, etc.
    """
    with state_lock:
        # Count objects per class
        counts = {}
        ids = []
        for det in detections:
            n = det['name']
            counts[n] = counts.get(n, 0) + 1
            if det['track_id'] != -1:
                ids.append(det['track_id'])

        state['object_counts']    = counts
        state['tracking_ids']     = ids
        state['total_detections'] = len(detections)
        state['fps']              = round(fps, 1)
        state['inference_ms']     = round(inference_ms, 1)
        state['frame_count']     += 1
        state['current_source']   = source

        # ── Voice announcements ───────────────────────────────────────────────
        if state['voice_enabled']:
            new_objects = set(counts.keys()) - state['announced_objects']
            for obj in new_objects:
                cnt = counts[obj]
                msg = f"{cnt} {obj}" if cnt == 1 else f"{cnt} {obj}s"
                announce(msg + " detected")
            state['announced_objects'] = set(counts.keys())


# =============================================================================
# Webcam Streaming Generator
# =============================================================================
def webcam_stream_generator():
    """
    A Python generator that:
    1. Opens the default webcam (index 0)
    2. Reads frames in a loop
    3. Runs YOLO detection on each frame
    4. Yields JPEG-encoded frames in multipart format for browser streaming
    """
    global latest_frame, video_writer

    cap = cv2.VideoCapture(0)  # 0 = default webcam

    if not cap.isOpened():
        # Send an error image if webcam cannot be opened
        error_img = create_error_frame("Webcam not available")
        _, jpeg = cv2.imencode('.jpg', error_img)
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n'
               + jpeg.tobytes() + b'\r\n')
        return

    # Optimize webcam settings
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)

    fps_timer  = time.time()
    fps_frames = 0
    current_fps = 0.0

    with state_lock:
        state['webcam_active'] = True
        state['current_source'] = 'Webcam'

    try:
        while state['webcam_active']:
            # If paused, send the last frame without processing
            if state['paused']:
                if latest_frame is not None:
                    with frame_lock:
                        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n'
                               + latest_frame + b'\r\n')
                time.sleep(0.05)
                continue

            ret, frame = cap.read()
            if not ret:
                break  # Camera disconnected

            # ── FPS calculation ───────────────────────────────────────────────
            fps_frames += 1
            elapsed = time.time() - fps_timer
            if elapsed >= 1.0:
                current_fps = fps_frames / elapsed
                fps_frames  = 0
                fps_timer   = time.time()

            # ── Run detection ─────────────────────────────────────────────────
            conf = state['confidence']
            annotated, detections, inf_ms = run_detection(frame, conf)

            # ── Overlay HUD (Heads-Up Display) ────────────────────────────────
            annotated = draw_hud(annotated, current_fps, inf_ms, detections)

            # ── Update shared state ───────────────────────────────────────────
            update_state_from_detections(
                detections, current_fps, inf_ms, 'Webcam'
            )

            # ── Write to recording if active ──────────────────────────────────
            if state['recording'] and video_writer is not None:
                video_writer.write(annotated)

            # ── Encode to JPEG and yield ──────────────────────────────────────
            _, jpeg = cv2.imencode(
                '.jpg', annotated, [cv2.IMWRITE_JPEG_QUALITY, 85]
            )
            jpeg_bytes = jpeg.tobytes()

            with frame_lock:
                latest_frame = jpeg_bytes

            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n'
                   + jpeg_bytes + b'\r\n')

    finally:
        cap.release()
        if video_writer is not None:
            video_writer.release()
            video_writer = None
        with state_lock:
            state['webcam_active'] = False


def draw_hud(frame, fps, inf_ms, detections):
    """
    Draw a transparent HUD overlay on the frame showing:
    - FPS counter (top-left)
    - Inference time (top-left)
    - Object count (top-right)
    """
    h, w = frame.shape[:2]
    overlay = frame.copy()

    # Semi-transparent dark bar at the top
    cv2.rectangle(overlay, (0, 0), (w, 50), (10, 10, 20), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    # FPS
    cv2.putText(frame, f"FPS: {fps:.1f}", (12, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 150), 2, cv2.LINE_AA)

    # Inference time
    cv2.putText(frame, f"Inf: {inf_ms:.1f}ms", (150, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2, cv2.LINE_AA)

    # Object count
    count_text = f"Objects: {len(detections)}"
    (tw, _), _ = cv2.getTextSize(count_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    cv2.putText(frame, count_text, (w - tw - 12, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 180, 0), 2, cv2.LINE_AA)

    # VisionTrack watermark
    cv2.putText(frame, "VisionTrack AI", (w // 2 - 80, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)

    return frame


def create_error_frame(message):
    """Create a black frame with an error message in the center."""
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.putText(frame, message, (50, 240),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 220), 2, cv2.LINE_AA)
    return frame


# =============================================================================
# Flask Routes — Pages
# =============================================================================

@app.route('/')
def index():
    """Serve the main dashboard page."""
    return render_template('index.html')


# =============================================================================
# Flask Routes — Webcam Streaming
# =============================================================================

@app.route('/video_feed')
def video_feed():
    """
    Stream MJPEG video to the browser.
    The browser requests this URL as an <img src="...">.
    """
    return Response(
        webcam_stream_generator(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


@app.route('/start_webcam', methods=['POST'])
def start_webcam():
    """Signal the backend to start webcam streaming."""
    with state_lock:
        state['webcam_active'] = True
        state['paused']        = False
        state['frame_count']   = 0
        state['announced_objects'] = set()
    return jsonify({'status': 'ok', 'message': 'Webcam starting'})


@app.route('/stop_webcam', methods=['POST'])
def stop_webcam():
    """Signal the backend to stop webcam streaming."""
    with state_lock:
        state['webcam_active'] = False
        state['paused']        = False
        state['current_source'] = 'None'
    return jsonify({'status': 'ok', 'message': 'Webcam stopped'})


@app.route('/pause_webcam', methods=['POST'])
def pause_webcam():
    """Pause the webcam stream (no new frames processed)."""
    with state_lock:
        state['paused'] = True
    return jsonify({'status': 'ok', 'paused': True})


@app.route('/resume_webcam', methods=['POST'])
def resume_webcam():
    """Resume a paused webcam stream."""
    with state_lock:
        state['paused'] = False
    return jsonify({'status': 'ok', 'paused': False})


# =============================================================================
# Flask Routes — Settings & State
# =============================================================================

@app.route('/set_confidence', methods=['POST'])
def set_confidence():
    """Update the detection confidence threshold (0.1 – 0.9)."""
    data = request.get_json()
    conf = float(data.get('confidence', 0.4))
    conf = max(0.05, min(0.95, conf))  # Clamp to valid range
    with state_lock:
        state['confidence'] = conf
    return jsonify({'status': 'ok', 'confidence': conf})


@app.route('/set_voice', methods=['POST'])
def set_voice():
    """Enable or disable voice announcements."""
    data = request.get_json()
    enabled = bool(data.get('enabled', False))
    with state_lock:
        state['voice_enabled'] = enabled
        if not enabled:
            state['announced_objects'] = set()
    return jsonify({'status': 'ok', 'voice_enabled': enabled})


@app.route('/get_stats')
def get_stats():
    """
    Return current detection statistics as JSON.
    The frontend polls this every second to update the dashboard.
    """
    with state_lock:
        return jsonify({
            'fps':              state['fps'],
            'inference_ms':     state['inference_ms'],
            'frame_count':      state['frame_count'],
            'object_counts':    state['object_counts'],
            'tracking_ids':     state['tracking_ids'],
            'total_detections': state['total_detections'],
            'current_source':   state['current_source'],
            'model_name':       state['model_name'],
            'confidence':       round(state['confidence'] * 100),
            'voice_enabled':    state['voice_enabled'],
            'recording':        state['recording'],
            'webcam_active':    state['webcam_active'],
            'paused':           state['paused'],
        })


# =============================================================================
# Flask Routes — Image Detection
# =============================================================================

@app.route('/detect_image', methods=['POST'])
def detect_image():
    """
    Accept an uploaded image, run YOLO detection, and return:
    - The annotated image as base64
    - Detection data (objects, counts, timing)
    """
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400

    file = request.files['image']

    if file.filename == '':
        return jsonify({'error': 'Empty filename'}), 400

    if not allowed_image(file.filename):
        return jsonify({'error': 'Invalid image format. Use JPG, JPEG, or PNG.'}), 400

    try:
        # Read image bytes → OpenCV array
        img_bytes = file.read()
        img_array = np.frombuffer(img_bytes, np.uint8)
        frame     = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

        if frame is None:
            return jsonify({'error': 'Could not decode image'}), 400

        # Run detection
        conf = state['confidence']
        annotated, detections, inf_ms = run_detection(frame, conf)

        # Save original and output
        safe_name = secure_filename(file.filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        out_name  = f"detected_{timestamp}_{safe_name}"
        out_path  = os.path.join(OUTPUT_FOLDER, out_name)
        cv2.imwrite(out_path, annotated)

        # Encode annotated image to base64 for browser display
        _, buffer = cv2.imencode('.jpg', annotated, [cv2.IMWRITE_JPEG_QUALITY, 92])
        img_b64 = base64.b64encode(buffer).decode('utf-8')

        # Build object count summary
        counts = {}
        for det in detections:
            counts[det['name']] = counts.get(det['name'], 0) + 1

        # Add to history
        add_to_history(
            source=file.filename,
            source_type='Image',
            detections=detections,
            processing_time=inf_ms
        )

        with state_lock:
            state['current_source']   = 'Image'
            state['object_counts']    = counts
            state['total_detections'] = len(detections)
            state['inference_ms']     = round(inf_ms, 1)

        return jsonify({
            'status':        'ok',
            'image_b64':     img_b64,
            'detections':    detections,
            'object_counts': counts,
            'inference_ms':  round(inf_ms, 1),
            'total':         len(detections),
            'output_file':   out_name,
        })

    except Exception as e:
        return jsonify({'error': f'Detection failed: {str(e)}'}), 500


@app.route('/download_image/<filename>')
def download_image(filename):
    """Download a processed image output."""
    safe = secure_filename(filename)
    path = os.path.join(OUTPUT_FOLDER, safe)
    if not os.path.exists(path):
        return jsonify({'error': 'File not found'}), 404
    return send_file(path, as_attachment=True)


# =============================================================================
# Flask Routes — Video Detection
# =============================================================================

@app.route('/detect_video', methods=['POST'])
def detect_video():
    """
    Accept an uploaded video, process every frame with YOLO,
    save annotated output, and return the output filename.
    This runs synchronously (blocking) — fine for short clips.
    """
    if 'video' not in request.files:
        return jsonify({'error': 'No video uploaded'}), 400

    file = request.files['video']

    if file.filename == '':
        return jsonify({'error': 'Empty filename'}), 400

    if not allowed_video(file.filename):
        return jsonify({'error': 'Invalid format. Use MP4, AVI, or MOV.'}), 400

    try:
        safe_name  = secure_filename(file.filename)
        timestamp  = datetime.now().strftime('%Y%m%d_%H%M%S')
        input_path = os.path.join(UPLOAD_FOLDER, f"{timestamp}_{safe_name}")
        file.save(input_path)

        # Open video
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            return jsonify({'error': 'Could not open video file'}), 400

        # Video properties
        width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps    = cap.get(cv2.CAP_PROP_FPS) or 25
        total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Output video file
        out_name  = f"detected_{timestamp}_{safe_name.rsplit('.', 1)[0]}.mp4"
        out_path  = os.path.join(OUTPUT_FOLDER, out_name)
        fourcc    = cv2.VideoWriter_fourcc(*'mp4v')
        writer    = cv2.VideoWriter(out_path, fourcc, fps, (width, height))

        conf           = state['confidence']
        all_detections = []
        total_inf_ms   = 0.0
        frame_idx      = 0

        print(f"[INFO] Processing video: {total} frames at {fps:.1f} FPS")

        while True:
            ret, frame = cap.read()
            if not ret:
                break  # End of video

            annotated, detections, inf_ms = run_detection(frame, conf)
            annotated = draw_hud(annotated, fps, inf_ms, detections)
            writer.write(annotated)
            all_detections.extend(detections)
            total_inf_ms += inf_ms
            frame_idx += 1

            # Update state every 10 frames so frontend can see progress
            if frame_idx % 10 == 0:
                counts = {}
                for d in detections:
                    counts[d['name']] = counts.get(d['name'], 0) + 1
                update_state_from_detections(detections, fps, inf_ms, 'Video')

        cap.release()
        writer.release()

        # Count all unique objects across all frames
        all_counts = {}
        for d in all_detections:
            all_counts[d['name']] = all_counts.get(d['name'], 0) + 1

        avg_inf = round(total_inf_ms / max(frame_idx, 1), 1)

        # Add to history
        add_to_history(
            source=file.filename,
            source_type='Video',
            detections=all_detections,
            processing_time=avg_inf
        )

        return jsonify({
            'status':        'ok',
            'output_file':   out_name,
            'frame_count':   frame_idx,
            'object_counts': all_counts,
            'avg_inf_ms':    avg_inf,
            'total_objects': len(all_detections),
        })

    except Exception as e:
        return jsonify({'error': f'Video processing failed: {str(e)}'}), 500


@app.route('/download_video/<filename>')
def download_video(filename):
    """Download a processed video output."""
    safe = secure_filename(filename)
    path = os.path.join(OUTPUT_FOLDER, safe)
    if not os.path.exists(path):
        return jsonify({'error': 'File not found'}), 404
    return send_file(path, as_attachment=True, mimetype='video/mp4')


# =============================================================================
# Flask Routes — Snapshot
# =============================================================================

@app.route('/take_snapshot', methods=['POST'])
def take_snapshot():
    """
    Save the current webcam frame as a PNG snapshot.
    Returns the filename for download.
    """
    with frame_lock:
        current_frame = latest_frame

    if current_frame is None:
        return jsonify({'error': 'No active frame to snapshot'}), 400

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    snap_name = f"snapshot_{timestamp}.jpg"
    snap_path = os.path.join(SNAPSHOT_FOLDER, snap_name)

    with open(snap_path, 'wb') as f:
        f.write(current_frame)

    return jsonify({'status': 'ok', 'filename': snap_name})


@app.route('/download_snapshot/<filename>')
def download_snapshot(filename):
    """Download a saved snapshot."""
    safe = secure_filename(filename)
    path = os.path.join(SNAPSHOT_FOLDER, safe)
    if not os.path.exists(path):
        return jsonify({'error': 'Snapshot not found'}), 404
    return send_file(path, as_attachment=True)


# =============================================================================
# Flask Routes — Recording
# =============================================================================

@app.route('/start_recording', methods=['POST'])
def start_recording():
    """Start recording the webcam stream to a video file."""
    global video_writer, recording_path

    with state_lock:
        if state['recording']:
            return jsonify({'error': 'Already recording'}), 400

    timestamp    = datetime.now().strftime('%Y%m%d_%H%M%S')
    recording_path = os.path.join(OUTPUT_FOLDER, f"recording_{timestamp}.mp4")
    fourcc       = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(recording_path, fourcc, 20.0, (1280, 720))

    with state_lock:
        state['recording'] = True

    return jsonify({'status': 'ok', 'message': 'Recording started'})


@app.route('/stop_recording', methods=['POST'])
def stop_recording():
    """Stop recording and return the filename for download."""
    global video_writer, recording_path

    with state_lock:
        if not state['recording']:
            return jsonify({'error': 'Not currently recording'}), 400
        state['recording'] = False

    if video_writer is not None:
        video_writer.release()
        video_writer = None

    filename = os.path.basename(recording_path) if recording_path else None
    return jsonify({'status': 'ok', 'filename': filename})


@app.route('/download_recording/<filename>')
def download_recording(filename):
    """Download a completed recording."""
    safe = secure_filename(filename)
    path = os.path.join(OUTPUT_FOLDER, safe)
    if not os.path.exists(path):
        return jsonify({'error': 'Recording not found'}), 404
    return send_file(path, as_attachment=True, mimetype='video/mp4')


# =============================================================================
# Flask Routes — Detection History
# =============================================================================

def add_to_history(source, source_type, detections, processing_time):
    """Add a detection session to the history list."""
    counts = {}
    for d in detections:
        counts[d['name']] = counts.get(d['name'], 0) + 1

    entry = {
        'id':              len(state['detection_history']) + 1,
        'date':            datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'source':          source,
        'source_type':     source_type,
        'objects_found':   counts,
        'total_objects':   len(detections),
        'processing_time': round(processing_time, 1),
    }

    with state_lock:
        state['detection_history'].insert(0, entry)  # Newest first
        # Keep only last 50 entries
        state['detection_history'] = state['detection_history'][:50]


@app.route('/get_history')
def get_history():
    """Return detection history as JSON."""
    query = request.args.get('q', '').lower()
    with state_lock:
        history = state['detection_history']

    if query:
        history = [
            h for h in history
            if query in h['source'].lower()
            or query in h['source_type'].lower()
            or any(query in k.lower() for k in h['objects_found'].keys())
        ]

    return jsonify({'history': history})


@app.route('/clear_history', methods=['POST'])
def clear_history():
    """Clear all detection history."""
    with state_lock:
        state['detection_history'] = []
    return jsonify({'status': 'ok'})


# =============================================================================
# Flask Routes — Static file serving (uploads/outputs)
# =============================================================================

@app.route('/outputs/<filename>')
def serve_output(filename):
    return send_from_directory(OUTPUT_FOLDER, filename)


@app.route('/snapshots/<filename>')
def serve_snapshot(filename):
    return send_from_directory(SNAPSHOT_FOLDER, filename)


# =============================================================================
# Main Entry Point
# =============================================================================

if __name__ == '__main__':
    print("=" * 60)
    print("  VisionTrack AI — Starting Server")
    print("  Open http://localhost:5000 in your browser")
    print("=" * 60)

    # Pre-load the model so the first request is instant
    load_model()

    # Run Flask development server
    # For production: use gunicorn (see README)
    app.run(
        host='0.0.0.0',
        port=5000,
        debug=False,   # Set True during development
        threaded=True  # Allow multiple simultaneous requests
    )

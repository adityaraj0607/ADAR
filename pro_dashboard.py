import cv2
import time
import math
import numpy as np
import mediapipe as mp
from flask import Flask, Response, jsonify

# --- 1. AI Model Initialization (MediaPipe) ---
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True, # This gives us the detailed eye/lip landmarks
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5)

# --- 2. Drowsiness Logic Constants ---
# --- THIS IS YOUR FIRST FEATURE ---
EAR_THRESHOLD = 0.23 # Eye Aspect Ratio (EAR) threshold. Tune this value for your camera.
EAR_CONSEC_FRAMES = 48 # Number of consecutive frames eyes must be closed to trigger alert
                       # At ~24fps, 48 frames = 2 seconds. Let's make it 3 seconds.
EAR_CONSEC_FRAMES_ALERT = 72 # ~3 seconds (72 frames / 24 fps)

# Frame counter for drowsiness
FRAME_COUNTER = 0
# Timer for drowsiness
drowsy_start_time = None

# --- 3. Flask App Initialization ---
app = Flask(__name__)

# --- 4. OpenCV & Camera Setup ---
# !!! Change this to the camera index that works for you (e.g., 0, 1, 2) !!!
CAMERA_INDEX = 0 
cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)


# --- 5. Global State "Database" ---
# This is what our "Visum" UI will read
app_state = {
    "ear_value": 0.000,
    "eye_state": "FACE_NOT_FOUND",
    "head_position": "...",
    "yawn_state": "NOT_YAWNING", # We will implement this later
    "yawn_count": 0,
    "safety_status": "OFFLINE",
    "drowsy_counter_secs": 0,
    "gps_status": "Connected",   # Hard-coded for now
    "sos_status": "Unpushed",    # Hard-coded for now
    "console_log": "Initializing EyeOnDriver v2.0 (AI)..."
}

# --- 6. Helper Function for AI (EAR) ---

def get_ear(landmarks):
    """Calculates the Eye Aspect Ratio (EAR) from 6 eye landmarks."""
    try:
        # (p2 - p6) + (p3 - p5) / (2 * (p1 - p4))
        v1 = math.dist((landmarks[1].x, landmarks[1].y), (landmarks[5].x, landmarks[5].y))
        v2 = math.dist((landmarks[2].x, landmarks[2].y), (landmarks[4].x, landmarks[4].y))
        h = math.dist((landmarks[0].x, landmarks[0].y), (landmarks[3].x, landmarks[3].y))
        if h == 0: return 0.3 # Return average if horizontal is 0
        return (v1 + v2) / (2.0 * h)
    except:
        return 0.3 # Return average on any error

# --- 7. Main Video Processing Function (The "Engine") ---

def process_video_frames():
    """
    Generator function to process video, run AI, update state, and stream raw frames.
    """
    global app_state, FRAME_COUNTER, drowsy_start_time
    
    while True:
        success, frame = cap.read()
        if not success:
            app_state["safety_status"] = "OFFLINE"
            app_state["console_log"] = "ERROR: Camera feed lost!"
            print("Camera feed lost!")
            break
        
        frame = cv2.flip(frame, 1) # Selfie view
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(frame_rgb)
        
        if results.multi_face_landmarks:
            face_landmarks = results.multi_face_landmarks[0]
            
            # --- A. Calculate EAR (Drowsiness) ---
            left_eye_lm = [face_landmarks.landmark[i] for i in [362, 385, 387, 263, 373, 380]]
            right_eye_lm = [face_landmarks.landmark[i] for i in [33, 160, 158, 133, 153, 144]]
            
            left_ear = get_ear(left_eye_lm)
            right_ear = get_ear(right_eye_lm)
            ear = (left_ear + right_ear) / 2.0
            
            app_state["ear_value"] = ear
            app_state["eye_state"] = "EYE_PRESENT"

            # --- B. WORKING DROWSINESS FEATURE ---
            if ear < EAR_THRESHOLD:
                # Eyes are closed
                FRAME_COUNTER += 1
                app_state["eye_state"] = "EYES_CLOSED"
                
                # If timer just started, record the time
                if drowsy_start_time is None:
                    drowsy_start_time = time.time()
                
                # Update the UI timer
                duration = time.time() - drowsy_start_time
                app_state["drowsy_counter_secs"] = int(duration)
                
                # If eyes closed for > 3 seconds, trigger DANGER
                if FRAME_COUNTER > EAR_CONSEC_FRAMES_ALERT:
                    app_state["safety_status"] = "DANGER"
                    app_state["console_log"] = f"ALERT! Drowsy for {duration:.1f}s!"
                    # !!! THIS IS WHERE YOU SEND THE ALARM TO ESP32 !!!
                
                # If eyes closed, but not yet danger
                elif FRAME_COUNTER > EAR_CONSEC_FRAMES:
                    app_state["safety_status"] = "WARNING"
                    app_state["console_log"] = "Warning: Drowsiness detected."

            else:
                # Eyes are open
                FRAME_COUNTER = 0
                drowsy_start_time = None
                app_state["safety_status"] = "SAFE"
                app_state["eye_state"] = "EYES_OPEN"
                app_state["drowsy_counter_secs"] = 0
                app_state["console_log"] = "System Active. Driver is Alert."
            
            # (We will add Head Pose and Yawn here later)
            app_state["head_position"] = "FACE_CENTRE"

        else:
            # No face found
            FRAME_COUNTER = 0
            drowsy_start_time = None
            app_state["safety_status"] = "WARNING"
            app_state["eye_state"] = "FACE_NOT_FOUND"
            app_state["console_log"] = "Warning: No face detected."
            app_state["ear_value"] = 0.000
            app_state["drowsy_counter_secs"] = 0


        # --- C. Stream the *RAW* Frame ---
        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

# --- 8. Flask HTTP Routes ---

@app_state('/')
def index():
    """Serves the main HTML page (The "Visum" UI)"""
    # This HTML/CSS is from your "advanced_dashboard.py"
    return """
    <html>
    <head>
        <title>EyeOnDriver - AI Dashboard v2.1</title>
        <style>
            /* --- Global Styles --- */
            body {
                background-color: #333; margin: 0; padding: 10px;
                font-family: 'Segoe UI', Arial, sans-serif;
                color: #333; overflow: hidden;
            }
            .panel-title {
                font-size: 1.1em; font-weight: bold; color: #555;
                padding: 5px 10px; background-color: #ddd;
                border-top-left-radius: 8px; border-top-right-radius: 8px;
            }
            /* --- Grid Layout --- */
            .grid-container {
                display: grid;
                grid-template-columns: 320px 1fr 280px;
                grid-template-rows: auto 1fr auto;
                grid-template-areas:
                    "header header header"
                    "left video right"
                    "left console right";
                height: 97vh; gap: 10px;
            }
            /* --- Header --- */
            .header {
                grid-area: header; font-size: 2.5em;
                font-weight: bold; color: white;
            }
            .header span { color: #ff6600; } /* Orange highlight */

            /* --- Left Panel (Orange) --- */
            .panel-left {
                grid-area: left; background-color: #ff6600;
                border-radius: 8px; padding: 15px;
                display: flex; flex-direction: column; gap: 15px;
            }
            .data-box {
                background-color: white; border-radius: 5px; padding: 10px;
            }
            .data-box .label {
                font-size: 0.9em; font-weight: bold; color: #555;
                display: block; margin-bottom: 5px;
            }
            .data-box .value-main {
                font-size: 2.5em; font-weight: bold; color: #000;
            }
            .data-box .value-text, .data-box .value-text-red {
                font-size: 1.8em; font-weight: bold;
            }
            .data-box .value-text { color: #007bff; } /* Blue */
            .data-box .value-text-red { color: #dc3545; } /* Red */
            
            .data-box .sub-box {
                display: flex; justify-content: space-between; font-size: 1.1em;
            }
            /* --- Video Panel --- */
            .panel-video {
                grid-area: video; background-color: #f0f0f0;
                border-radius: 8px; overflow: hidden;
            }
            .panel-video img {
                width: 100%; height: calc(100% - 34px);
                object-fit: cover;
            }
            /* --- Right Panel --- */
            .panel-right {
                grid-area: right; display: flex;
                flex-direction: column; gap: 10px;
            }
            .panel-right .data-box-right {
                background-color: #f0f0f0; padding: 15px;
                border-radius: 8px; flex-grow: 1;
            }
            .panel-right .label {
                font-size: 1.2em; font-weight: bold; color: #555;
                display: block; margin-bottom: 10px;
            }
            .value-status-safe, .value-status-warn, .value-status-danger {
                font-size: 3em; font-weight: bold;
            }
            .value-status-safe { color: #28a745; } /* Green */
            .value-status-warn { color: #ffc107; } /* Yellow */
            .value-status-danger { color: #dc3545; } /* Red */
            
            .value-counter { font-size: 2.5em; color: #333; }
            .value-sub-text { font-size: 1.5em; color: #007bff; }
            
            /* --- Console Panel --- */
            .panel-console {
                grid-area: console; background-color: #f0f0f0;
                border-radius: 8px; overflow: hidden;
            }
            .console-log {
                height: calc(100% - 34px); background-color: #000;
                color: #00ff00; /* Green text */
                font-family: 'Consolas', 'Courier New', monospace;
                padding: 10px; overflow-y: auto;
            }
            .console-log.warn { color: #ffc107; } /* Yellow */
            .console-log.danger { color: #dc3545; } /* Red */
        </style>
    </head>
    <body>
        <div class="grid-container">
            <div class="header">EyeOnDriver / <span>Multivarient v2.1-AI</span></div>

            <div class="panel-left">
                <div class="data-box">
                    <span class="label">Mean EAR (L + R)</span>
                    <span class="value-main" id="ear-value">0.000</span>
                </div>
                <div class="data-box">
                    <span class="label">Eye State</span>
                    <span class="value-text" id="eye-state">...</span>
                </div>
                <div class="data-box">
                    <span class="label">Head Position State</span>
                    <span class="value-text-red" id="head-position">...</span>
                </div>
                <div class="data-box">
                    <span class="label">Yawning</span>
                    <div class="sub-box">
                        <span>State: <b id="yawn-state">...</b></span>
                        <span>Count: <b id="yawn-count">0</b></span>
                    </div>
                </div>
            </div>

            <div class="panel-video">
                <div class="panel-title">VideoFeed (AI Model)</div>
                <img src="/video_feed">
            </div>

            <div class="panel-right">
                <div class="data-box-right">
                    <span class="label">Safety Status</span>
                    <span class="value-status-safe" id="safety-status">...</span>
                </div>
                <div class="data-box-right">
                    <span class="label">Counter</span>
                    <span class="value-counter" id="drowsy-counter">0 Secs</span>
                </div>
                <div class="data-box-right">
                    <span class="label">GPS Status</span>
                    <span class="value-sub-text" id="gps-status">...</span>
                </div>
                <div class="data-box-right">
                    <span class="label">SOS Status</span>
                    <span class="value-sub-text" id="sos-status">...</span>
                </div>
            </div>

            <div class="panel-console">
                <div class="panel-title">*Console</div>
                <div class="console-log" id="console-log">Connecting...</div>
            </div>
        </div>

        <script>
            function updateData() {
                fetch('/data_feed')
                    .then(response => response.json())
                    .then(data => {
                        // Left Panel
                        document.getElementById('ear-value').textContent = data.ear_value.toFixed(3);
                        
                        const eyeStateEl = document.getElementById('eye-state');
                        eyeStateEl.textContent = data.eye_state;
                        if(data.eye_state === 'EYES_CLOSED') {
                            eyeStateEl.className = 'value-text-red';
                        } else {
                            eyeStateEl.className = 'value-text';
                        }
                        
                        document.getElementById('head-position').textContent = data.head_position;
                        document.getElementById('yawn-state').textContent = data.yawn_state;
                        document.getElementById('yawn-count').textContent = data.yawn_count;

                        // Right Panel
                        const safetyStatusEl = document.getElementById('safety-status');
                        safetyStatusEl.textContent = data.safety_status;
                        if (data.safety_status === 'SAFE') {
                            safetyStatusEl.className = 'value-status-safe';
                        } else if (data.safety_status === 'WARNING') {
                            safetyStatusEl.className = 'value-status-warn';
                        } else {
                            safetyStatusEl.className = 'value-status-danger';
                        }
                        
                        document.getElementById('drowsy-counter').textContent = data.drowsy_counter_secs + ' Secs';
                        document.getElementById('gps-status').textContent = data.gps_status;
                        document.getElementById('sos-status').textContent = data.sos_status;
                        
                        // Console
                        const consoleEl = document.getElementById('console-log');
                        consoleEl.textContent = data.console_log;
                        if(data.safety_status === 'DANGER') {
                            consoleEl.className = 'console-log danger';
                        } else if (data.safety_status === 'WARNING') {
                            consoleEl.className = 'console-log warn';
                        } else {
                            consoleEl.className = 'console-log';
                        }
                    })
                    .catch(error => console.error('Error fetching data:', error));
            }
            
            // Update more frequently for smoother UI
            setInterval(updateData, 200);
            updateData(); // Run once on load
        </script>
    </body>
    </html>
    """

@app.route('/video_feed')
def video_feed():
    """The route that streams the raw video."""
    return Response(process_video_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/data_feed')
def data_feed():
    """The route that provides the live data as JSON."""
    return jsonify(app_state)

# --- Start the Web Server ---
if __name__ == '__main__':
    print("Starting Visum AI Dashboard server...")
    print(f"Open your browser and go to http://127.0.0.1:5000")
    print("This script uses the REAL MediaPipe AI model. No keypress needed.")
    print("Close your eyes for ~3 seconds to test the drowsiness alert.")
    print("Press Ctrl+C in this terminal to stop.")
    app.run(host='0.0.0.0', port=5000, debug=False)
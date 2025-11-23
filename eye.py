import cv2
import time
import mediapipe as mp
from flask import Flask, Response, jsonify
from scipy.spatial import distance as dist
import numpy as np
import requests
import logging
from collections import deque
from datetime import datetime
import threading

# --- Flask App Initialization ---
app = Flask(__name__)
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Owner Dashboard Configuration
OWNER_DASHBOARD_URL = "http://127.0.0.1:8000/api/alert/new"
VEHICLE_ID = 1  # Default vehicle ID

# --- MediaPipe Face Mesh Initialization ---
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Camera Configuration
CAMERA_INDEX = 0

def open_camera(idx):
    """Try to open camera at given index"""
    cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 20)
    return cap

cap = open_camera(CAMERA_INDEX)
if cap is None:
    for i in range(0, 5):
        cap = open_camera(i)
        if cap:
            CAMERA_INDEX = i
            break

# Detection Parameters
EAR_THRESHOLD = 0.25
DROWSY_TIME_LIMIT = 3.0
MAR_THRESHOLD = 0.6
YAWN_LIMIT = 3
HEAD_TURN_THRESHOLD = 0.15

# Landmark indices
LEFT_EYE_INDICES = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_INDICES = [362, 385, 387, 263, 373, 380]
MOUTH_INDICES = [61, 291, 0, 17, 269, 37]

# Global State
app_state = {
    "ear_value": 0.300,
    "mar_value": 0.0,
    "eye_state": "EYES_OPEN",
    "head_position": "FACE_CENTRE",
    "yawn_state": "NOT_YAWNING",
    "yawn_count": 0,
    "safety_status": "SAFE",
    "drowsy_counter_secs": 0.0,
    "last_alert_time": 0,
    "is_drowsy": False,
    "drowsy_start_time": None,
    "yawn_timestamps": deque(maxlen=10),
    "total_alerts_sent": 0
}

def calculate_ear(eye_landmarks):
    """Calculate Eye Aspect Ratio"""
    A = dist.euclidean(eye_landmarks[1], eye_landmarks[5])
    B = dist.euclidean(eye_landmarks[2], eye_landmarks[4])
    C = dist.euclidean(eye_landmarks[0], eye_landmarks[3])
    return (A + B) / (2.0 * C) if C > 0 else 0.0

def calculate_mar(mouth_landmarks):
    """Calculate Mouth Aspect Ratio"""
    A = dist.euclidean(mouth_landmarks[1], mouth_landmarks[5])
    B = dist.euclidean(mouth_landmarks[2], mouth_landmarks[4])
    C = dist.euclidean(mouth_landmarks[0], mouth_landmarks[3])
    return (A + B) / (2.0 * C) if C > 0 else 0.0

def send_alert_to_dashboard(alert_data):
    """Send alert to owner dashboard"""
    try:
        response = requests.post(OWNER_DASHBOARD_URL, json=alert_data, timeout=3)
        if response.status_code == 201:
            app_state['total_alerts_sent'] += 1
            logging.info(f"✅ Alert sent to dashboard (Total: {app_state['total_alerts_sent']})")
            return True
        return False
    except Exception as e:
        logging.error(f"❌ Failed to send alert: {e}")
        return False

def process_detection():
    """Background thread for face detection"""
    global app_state
    
    if cap is None:
        logging.error("❌ Camera not available")
        return
    
    while True:
        success, frame = cap.read()
        if not success:
            time.sleep(0.1)
            continue
        
        try:
            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_height, frame_width = frame.shape[:2]
            
            results = face_mesh.process(rgb_frame)
            
            if results.multi_face_landmarks:
                face_landmarks = results.multi_face_landmarks[0]
                
                # Get landmarks
                left_eye = [(int(face_landmarks.landmark[i].x * frame_width), 
                            int(face_landmarks.landmark[i].y * frame_height)) 
                           for i in LEFT_EYE_INDICES]
                right_eye = [(int(face_landmarks.landmark[i].x * frame_width), 
                             int(face_landmarks.landmark[i].y * frame_height)) 
                            for i in RIGHT_EYE_INDICES]
                mouth = [(int(face_landmarks.landmark[i].x * frame_width), 
                         int(face_landmarks.landmark[i].y * frame_height)) 
                        for i in MOUTH_INDICES]
                
                # Calculate metrics
                left_ear = calculate_ear(np.array(left_eye))
                right_ear = calculate_ear(np.array(right_eye))
                avg_ear = (left_ear + right_ear) / 2.0
                mar = calculate_mar(np.array(mouth))
                
                app_state["ear_value"] = avg_ear
                app_state["mar_value"] = mar
                
                # Yawn detection
                current_time = time.time()
                if mar > MAR_THRESHOLD:
                    if not app_state.get("is_yawning", False):
                        app_state["is_yawning"] = True
                        app_state["yawn_count"] += 1
                        app_state["yawn_timestamps"].append(current_time)
                        
                        # Remove old yawns (older than 60 seconds)
                        while app_state["yawn_timestamps"] and \
                              (current_time - app_state["yawn_timestamps"][0]) > 60:
                            app_state["yawn_timestamps"].popleft()
                        
                        yawns_in_minute = len(app_state["yawn_timestamps"])
                        
                        if yawns_in_minute >= YAWN_LIMIT:
                            app_state["yawn_state"] = "EXCESSIVE_YAWNING"
                            app_state["safety_status"] = "WARNING"
                            
                            # Send yawn alert
                            if current_time - app_state["last_alert_time"] > 30:
                                alert_data = {
                                    'vehicle_id': VEHICLE_ID,
                                    'alert_type': 'EXCESSIVE_YAWNING',
                                    'severity': 'WARNING',
                                    'yawn_count': yawns_in_minute,
                                    'mar_value': mar,
                                    'notes': f'Driver yawned {yawns_in_minute} times in last minute'
                                }
                                send_alert_to_dashboard(alert_data)
                                app_state["last_alert_time"] = current_time
                        else:
                            app_state["yawn_state"] = "YAWNING"
                else:
                    app_state["is_yawning"] = False
                    if len(app_state["yawn_timestamps"]) < YAWN_LIMIT:
                        app_state["yawn_state"] = "NOT_YAWNING"
                
                # Drowsiness detection
                if avg_ear < EAR_THRESHOLD:
                    app_state["eye_state"] = "EYES_CLOSED"
                    
                    if app_state["drowsy_start_time"] is None:
                        app_state["drowsy_start_time"] = current_time
                        app_state["is_drowsy"] = True
                    
                    drowsy_duration = current_time - app_state["drowsy_start_time"]
                    app_state["drowsy_counter_secs"] = round(drowsy_duration, 1)
                    
                    if drowsy_duration >= DROWSY_TIME_LIMIT:
                        app_state["safety_status"] = "DANGER"
                        app_state["head_position"] = "DROWSY_ALERT"
                        
                        # Send drowsiness alert every 10 seconds
                        if current_time - app_state["last_alert_time"] > 10:
                            alert_data = {
                                'vehicle_id': VEHICLE_ID,
                                'alert_type': 'DROWSINESS',
                                'severity': 'DANGER',
                                'ear_value': avg_ear,
                                'drowsy_duration': drowsy_duration,
                                'eye_state': 'EYES_CLOSED',
                                'notes': f'Driver drowsy for {drowsy_duration:.1f} seconds'
                            }
                            send_alert_to_dashboard(alert_data)
                            app_state["last_alert_time"] = current_time
                    else:
                        app_state["safety_status"] = "WARNING"
                else:
                    app_state["eye_state"] = "EYES_OPEN"
                    
                    if app_state["is_drowsy"]:
                        app_state["is_drowsy"] = False
                        app_state["drowsy_start_time"] = None
                        app_state["drowsy_counter_secs"] = 0.0
                        
                        if len(app_state["yawn_timestamps"]) < YAWN_LIMIT:
                            app_state["safety_status"] = "SAFE"
                            app_state["head_position"] = "FACE_CENTRE"
            else:
                app_state["eye_state"] = "NO_FACE_DETECTED"
                app_state["head_position"] = "NO_FACE"
                if app_state["is_drowsy"]:
                    app_state["is_drowsy"] = False
                    app_state["drowsy_start_time"] = None
                    app_state["drowsy_counter_secs"] = 0.0
            
            time.sleep(0.05)  # 20 FPS
        
        except Exception as e:
            logging.error(f"Detection error: {e}")
            continue

# --- Flask Routes ---
@app.route('/')
def index():
    """Simple monitoring dashboard without video feed"""
    return """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>EyeOnDriver - Driver Monitoring</title>
        <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap" rel="stylesheet">
        <style>
            * { margin: 0; padding: 0; box-sizing: border-box; }
            body {
                font-family: 'Inter', sans-serif;
                background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
                min-height: 100vh;
                display: flex;
                align-items: center;
                justify-content: center;
                padding: 20px;
            }
            .container {
                max-width: 800px;
                width: 100%;
                background: white;
                border-radius: 24px;
                box-shadow: 0 20px 60px rgba(0,0,0,0.3);
                overflow: hidden;
            }
            .header {
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                padding: 32px;
                text-align: center;
                color: white;
            }
            .header h1 {
                font-size: 32px;
                font-weight: 800;
                margin-bottom: 8px;
            }
            .header p {
                opacity: 0.9;
                font-size: 14px;
            }
            .status-grid {
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
                gap: 20px;
                padding: 32px;
            }
            .status-card {
                background: #f8f9fa;
                padding: 24px;
                border-radius: 16px;
                border-left: 4px solid #667eea;
                transition: transform 0.3s;
            }
            .status-card:hover {
                transform: translateY(-4px);
                box-shadow: 0 8px 24px rgba(0,0,0,0.1);
            }
            .status-label {
                font-size: 12px;
                color: #6c757d;
                text-transform: uppercase;
                font-weight: 600;
                letter-spacing: 0.5px;
                margin-bottom: 8px;
            }
            .status-value {
                font-size: 32px;
                font-weight: 800;
                color: #212529;
            }
            .status-value.safe { color: #28a745; }
            .status-value.warning { color: #ffc107; }
            .status-value.danger { color: #dc3545; }
            .footer {
                background: #f8f9fa;
                padding: 20px 32px;
                border-top: 1px solid #dee2e6;
                display: flex;
                justify-content: space-between;
                align-items: center;
            }
            .live-indicator {
                display: flex;
                align-items: center;
                gap: 8px;
                color: #28a745;
                font-weight: 600;
                font-size: 14px;
            }
            .live-dot {
                width: 10px;
                height: 10px;
                background: #28a745;
                border-radius: 50%;
                animation: pulse 2s infinite;
            }
            @keyframes pulse {
                0%, 100% { opacity: 1; }
                50% { opacity: 0.3; }
            }
            .alert-badge {
                background: #dc3545;
                color: white;
                padding: 6px 12px;
                border-radius: 20px;
                font-size: 12px;
                font-weight: 600;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <div class="header">
                <h1>👁️ EyeOnDriver</h1>
                <p>Real-time Driver Drowsiness Detection System</p>
            </div>
            
            <div class="status-grid">
                <div class="status-card">
                    <div class="status-label">Safety Status</div>
                    <div id="safety-status" class="status-value safe">SAFE</div>
                </div>
                
                <div class="status-card">
                    <div class="status-label">Eye State</div>
                    <div id="eye-state" class="status-value">OPEN</div>
                </div>
                
                <div class="status-card">
                    <div class="status-label">Yawn Count</div>
                    <div id="yawn-count" class="status-value">0</div>
                </div>
                
                <div class="status-card">
                    <div class="status-label">Drowsy Time</div>
                    <div id="drowsy-time" class="status-value">0.0s</div>
                </div>
                
                <div class="status-card">
                    <div class="status-label">EAR Value</div>
                    <div id="ear-value" class="status-value" style="font-size:24px">0.000</div>
                </div>
                
                <div class="status-card">
                    <div class="status-label">Alerts Sent</div>
                    <div id="alerts-sent" class="status-value">0</div>
                </div>
            </div>
            
            <div class="footer">
                <div class="live-indicator">
                    <div class="live-dot"></div>
                    <span>LIVE MONITORING</span>
                </div>
                <div id="last-update" style="color:#6c757d;font-size:12px;">Updating...</div>
            </div>
        </div>

        <script>
            function updateStatus() {
                fetch('/data_feed')
                    .then(r => r.json())
                    .then(data => {
                        const safetyEl = document.getElementById('safety-status');
                        safetyEl.textContent = data.safety_status;
                        safetyEl.className = 'status-value ' + 
                            (data.safety_status === 'SAFE' ? 'safe' : 
                             data.safety_status === 'WARNING' ? 'warning' : 'danger');
                        
                        document.getElementById('eye-state').textContent = 
                            data.eye_state.replace('_', ' ');
                        document.getElementById('yawn-count').textContent = data.yawn_count;
                        document.getElementById('drowsy-time').textContent = 
                            data.drowsy_counter_secs.toFixed(1) + 's';
                        document.getElementById('ear-value').textContent = 
                            data.ear_value.toFixed(3);
                        document.getElementById('alerts-sent').textContent = 
                            data.total_alerts_sent || 0;
                        
                        const now = new Date();
                        document.getElementById('last-update').textContent = 
                            'Updated: ' + now.toLocaleTimeString();
                    })
                    .catch(e => console.error('Update failed:', e));
            }
            
            setInterval(updateStatus, 1000);
            updateStatus();
        </script>
    </body>
    </html>
    """

@app.route('/data_feed')
def data_feed():
    """Return current detection state as JSON"""
    return jsonify({
        'safety_status': app_state['safety_status'],
        'ear_value': app_state['ear_value'],
        'mar_value': app_state['mar_value'],
        'eye_state': app_state['eye_state'],
        'head_position': app_state['head_position'],
        'yawn_state': app_state['yawn_state'],
        'yawn_count': app_state['yawn_count'],
        'drowsy_counter_secs': app_state['drowsy_counter_secs'],
        'total_alerts_sent': app_state['total_alerts_sent'],
        'timestamp': datetime.now().isoformat()
    })

if __name__ == '__main__':
    print("=" * 70)
    print("👁️  EyeOnDriver - Driver Monitoring System v3.0")
    print("=" * 70)
    print(f"✅ Camera: index {CAMERA_INDEX}")
    print(f"✅ No video streaming (performance optimized)")
    print(f"✅ Auto-alert to dashboard enabled")
    print("\n🌐 Driver Panel: http://127.0.0.1:5000")
    print("🔗 Owner Dashboard: http://127.0.0.1:8000")
    print("=" * 70)
    print("\n⏳ Starting detection thread and Flask server...\n")
    
    # Start detection thread
    detection_thread = threading.Thread(target=process_detection, daemon=True)
    detection_thread.start()
    
    try:
        app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
    finally:
        if cap:
            cap.release()
        cv2.destroyAllWindows()
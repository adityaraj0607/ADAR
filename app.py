import cv2
import time
import mediapipe as mp
from flask import Flask, Response, jsonify, request, make_response
from scipy.spatial import distance as dist
import numpy as np
import requests
import logging
from collections import deque
import base64
import io
import json

# --- Flask App Initialization ---
app = Flask(__name__)
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Add this configuration after Flask app initialization
OWNER_DASHBOARD_URL = "http://127.0.0.1:8000/api/alert/new"
# --- MediaPipe Face Mesh Initialization ---
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# --- OpenCV Configuration with Fallback ---
CAMERA_INDEX = 0  # Changed back to 0 (default camera)

def open_camera(idx):
    """Try to open camera at given index with proper settings."""
    logging.info(f"Attempting to open camera at index {idx}...")
    cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)  # Added CAP_DSHOW for Windows
    if not cap.isOpened():
        try:
            cap.release()
        except:
            pass
        logging.warning(f"Failed to open camera at index {idx}")
        return None
    
    # Set camera properties
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    # Test read
    ret, frame = cap.read()
    if not ret or frame is None:
        logging.warning(f"Camera at index {idx} opened but cannot read frames")
        cap.release()
        return None
    
    logging.info(f"✅ Successfully opened camera at index {idx}, frame shape: {frame.shape}")
    return cap

# Try primary camera index
cap = open_camera(CAMERA_INDEX)

# Fallback: try indices 0-4 if primary fails
if cap is None:
    logging.warning(f"Camera index {CAMERA_INDEX} failed, trying fallback indices...")
    for i in range(0, 5):
        if i == CAMERA_INDEX:
            continue
        cap = open_camera(i)
        if cap:
            CAMERA_INDEX = i
            logging.info(f"✅ Camera opened successfully at index {i}")
            break

if cap is None:
    logging.error("❌ No camera could be opened. Check camera permissions and availability.")
else:
    logging.info(f"✅ Camera initialized on index {CAMERA_INDEX}")

# --- Drowsiness Detection Parameters ---
EAR_THRESHOLD = 0.25
DROWSY_TIME_LIMIT = 3.0
MAR_THRESHOLD = 0.6
YAWN_TIME_WINDOW = 60.0
YAWN_LIMIT = 5

# Head position thresholds
HEAD_TURN_THRESHOLD = 0.15
HEAD_TILT_THRESHOLD = 0.10

# Eye landmarks indices for MediaPipe Face Mesh
LEFT_EYE_INDICES = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_INDICES = [362, 385, 387, 263, 373, 380]

# Mouth landmarks indices for yawn detection
MOUTH_INDICES = [61, 291, 0, 17, 269, 37]

# Face landmarks for head pose detection
NOSE_TIP = 1
CHIN = 152
FOREHEAD = 10
LEFT_EYE_CORNER = 33
RIGHT_EYE_CORNER = 263
LEFT_FACE = 234
RIGHT_FACE = 454

# --- Global State Variables ---
app_state = {
    "is_drowsy": False,
    "drowsy_start_time": None,
    "ear_value": 0.300,
    "eye_state": "EYES_OPEN",
    "head_position": "FACE_CENTRE",
    "yawn_state": "NOT_YAWNING",
    "yawn_count": 0,
    "yawn_timestamps": deque(),
    "is_yawning": False,
    "mar_value": 0.0,
    "safety_status": "SAFE",
    "drowsy_counter_secs": 0.0,
    "gps_status": "Disconnected",
    "gps_city": "",
    "gps_coords": None,
    "sos_status": "Unpushed",
    "console_log": "System Initialized. EyeOnDriver v2.0 - Drowsiness Detection Active"
}

def calculate_ear(eye_landmarks):
    """Calculate Eye Aspect Ratio (EAR) for drowsiness detection."""
    A = dist.euclidean(eye_landmarks[1], eye_landmarks[5])
    B = dist.euclidean(eye_landmarks[2], eye_landmarks[4])
    C = dist.euclidean(eye_landmarks[0], eye_landmarks[3])
    ear = (A + B) / (2.0 * C)
    return ear

def calculate_mar(mouth_landmarks):
    """Calculate Mouth Aspect Ratio (MAR) for yawn detection."""
    A = dist.euclidean(mouth_landmarks[1], mouth_landmarks[5])
    B = dist.euclidean(mouth_landmarks[2], mouth_landmarks[4])
    C = dist.euclidean(mouth_landmarks[0], mouth_landmarks[3])
    if C == 0:
        return 0.0
    mar = (A + B) / (2.0 * C)
    return mar

def detect_head_position(landmarks, frame_width, frame_height):
    """Detect head position based on face landmarks."""
    nose_tip = landmarks[NOSE_TIP]
    left_eye = landmarks[LEFT_EYE_CORNER]
    right_eye = landmarks[RIGHT_EYE_CORNER]
    left_face = landmarks[LEFT_FACE]
    right_face = landmarks[RIGHT_FACE]
    forehead = landmarks[FOREHEAD]
    chin = landmarks[CHIN]
    
    face_center_x = (left_eye.x + right_eye.x) / 2.0
    face_center_y = (left_eye.y + right_eye.y) / 2.0
    
    horizontal_deviation = nose_tip.x - face_center_x
    vertical_deviation = nose_tip.y - face_center_y
    
    face_width = abs(right_face.x - left_face.x)
    face_height = abs(chin.y - forehead.y)
    
    horizontal_ratio = horizontal_deviation / face_width if face_width > 0 else 0
    vertical_ratio = vertical_deviation / face_height if face_height > 0 else 0
    
    position = "FACE_CENTRE"
    
    if horizontal_ratio < -HEAD_TURN_THRESHOLD:
        position = "FACE_LEFT"
    elif horizontal_ratio > HEAD_TURN_THRESHOLD:
        position = "FACE_RIGHT"
    
    if vertical_ratio < -HEAD_TILT_THRESHOLD:
        position = "FACE_UP"
    elif vertical_ratio > HEAD_TILT_THRESHOLD:
        position = "FACE_DOWN"
    
    return position

def get_eye_landmarks(landmarks, indices, frame_width, frame_height):
    """Extract eye landmark coordinates."""
    coords = []
    for idx in indices:
        x = int(landmarks[idx].x * frame_width)
        y = int(landmarks[idx].y * frame_height)
        coords.append((x, y))
    return np.array(coords)

def get_mouth_landmarks(landmarks, indices, frame_width, frame_height):
    """Extract mouth landmark coordinates."""
    coords = []
    for idx in indices:
        x = int(landmarks[idx].x * frame_width)
        y = int(landmarks[idx].y * frame_height)
        coords.append((x, y))
    return np.array(coords)

def clean_old_yawns():
    """Remove yawn timestamps older than YAWN_TIME_WINDOW."""
    current_time = time.time()
    while app_state["yawn_timestamps"] and (current_time - app_state["yawn_timestamps"][0]) > YAWN_TIME_WINDOW:
        app_state["yawn_timestamps"].popleft()

def process_video_frames():
    """Generator function to process video frames."""
    global app_state
    
    if cap is None or not cap.isOpened():
        logging.error("❌ Camera not available in process_video_frames")
        return
    
    frame_count = 0
    
    while True:
        success, frame = cap.read()
        
        if not success or frame is None:
            logging.error(f"❌ Failed to read frame {frame_count}")
            app_state["console_log"] = "ERROR: Camera feed lost!"
            time.sleep(0.1)
            continue
        
        frame_count += 1
        
        try:
            # Flip frame horizontally for mirror view
            frame = cv2.flip(frame, 1)
            
            # Convert to RGB for MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Get frame dimensions
            frame_height, frame_width = frame.shape[:2]
            
            # Process frame with MediaPipe
            results = face_mesh.process(rgb_frame)
            
            if results.multi_face_landmarks:
                face_landmarks = results.multi_face_landmarks[0]
                
                # Detect head position
                head_position = detect_head_position(face_landmarks.landmark, frame_width, frame_height)
                
                if app_state["safety_status"] != "DANGER":
                    app_state["head_position"] = head_position
                
                # Get eye landmarks
                left_eye = get_eye_landmarks(face_landmarks.landmark, LEFT_EYE_INDICES, frame_width, frame_height)
                right_eye = get_eye_landmarks(face_landmarks.landmark, RIGHT_EYE_INDICES, frame_width, frame_height)
                
                # Calculate EAR
                left_ear = calculate_ear(left_eye)
                right_ear = calculate_ear(right_eye)
                avg_ear = (left_ear + right_ear) / 2.0
                app_state["ear_value"] = avg_ear
                
                # Get mouth landmarks and calculate MAR
                mouth = get_mouth_landmarks(face_landmarks.landmark, MOUTH_INDICES, frame_width, frame_height)
                mar = calculate_mar(mouth)
                app_state["mar_value"] = mar
                
                # YAWN DETECTION
                if mar > MAR_THRESHOLD:
                    if not app_state["is_yawning"]:
                        app_state["is_yawning"] = True
                        app_state["yawn_count"] += 1
                        current_time = time.time()
                        app_state["yawn_timestamps"].append(current_time)
                        clean_old_yawns()
                        yawns_in_minute = len(app_state["yawn_timestamps"])
                        
                        logging.info(f"🥱 YAWN #{app_state['yawn_count']} detected! MAR: {mar:.3f}")
                        
                        if yawns_in_minute >= YAWN_LIMIT:
                            app_state["yawn_state"] = "EXCESSIVE_YAWNING"
                            app_state["console_log"] = f"⚠️ ALERT: {yawns_in_minute} yawns in 1 minute! Take a rest!"
                        else:
                            app_state["yawn_state"] = "YAWNING"
                            app_state["console_log"] = f"🥱 Yawn #{app_state['yawn_count']} | {yawns_in_minute}/5 in last minute"
                else:
                    if app_state["is_yawning"]:
                        app_state["is_yawning"] = False
                        clean_old_yawns()
                        yawns_in_minute = len(app_state["yawn_timestamps"])
                        if yawns_in_minute < YAWN_LIMIT:
                            app_state["yawn_state"] = "NOT_YAWNING"
                 # DROWSINESS DETECTION
                if avg_ear < EAR_THRESHOLD:
                    app_state["eye_state"] = "EYES_CLOSED"
                    
                    if app_state["drowsy_start_time"] is None:
                        app_state["drowsy_start_time"] = time.time()
                        app_state["is_drowsy"] = True
                        app_state["console_log"] = "⚠️ WARNING: Eyes closed!"
                    
                    drowsy_duration = time.time() - app_state["drowsy_start_time"]
                    app_state["drowsy_counter_secs"] = round(drowsy_duration, 1)
                    
                    if drowsy_duration >= DROWSY_TIME_LIMIT:
                        app_state["safety_status"] = "DANGER"
                        app_state["head_position"] = "ALERT_ACTIVE"
                        app_state["console_log"] = f"🚨 DANGER! Eyes closed {drowsy_duration:.1f}s!"
                    else:
                        app_state["safety_status"] = "WARNING"
                else:
                    # Eyes are OPEN
                    app_state["eye_state"] = "EYES_OPEN"
                    
                    if app_state["is_drowsy"]:
                        previous_duration = app_state["drowsy_counter_secs"]
                        app_state["is_drowsy"] = False
                        app_state["drowsy_start_time"] = None
                        app_state["drowsy_counter_secs"] = 0.0
                        app_state["console_log"] = f"✅ Alert cleared (was {previous_duration:.1f}s)"
                    
                    # Check yawn status to determine safety level
                    clean_old_yawns()
                    yawns_in_minute = len(app_state["yawn_timestamps"])
                    
                    if yawns_in_minute >= YAWN_LIMIT:
                        # Excessive yawning but eyes open = WARNING only
                        app_state["safety_status"] = "WARNING"
                        app_state["head_position"] = head_position
                    else:
                        # Eyes open, no excessive yawning = SAFE
                        app_state["safety_status"] = "SAFE"
                        app_state["head_position"] = head_position
                        app_state["console_log"] = f"✅ Alert cleared (was {previous_duration:.1f}s)"
            else:
                app_state["eye_state"] = "NO_FACE_DETECTED"
                app_state["head_position"] = "NO_FACE"
                app_state["console_log"] = "⚠️ No face detected"
                
                if app_state["is_drowsy"]:
                    app_state["is_drowsy"] = False
                    app_state["drowsy_start_time"] = None
                    app_state["drowsy_counter_secs"] = 0.0
                    app_state["safety_status"] = "SAFE"
            
            # Encode frame to JPEG
            encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 85]
            ret, buffer = cv2.imencode('.jpg', frame, encode_param)
            
            if not ret:
                logging.error("Failed to encode frame")
                continue
            
            frame_bytes = buffer.tobytes()
            
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        
        except Exception as e:
            logging.exception(f"Error processing frame: {e}")
            continue


# --- Flask Routes ---

@app.route('/')
def index():
    """Serves the main HTML page."""
    return """
    <!doctype html>
    <html>
    <head>
      <meta charset="utf-8">
      <meta name="viewport" content="width=device-width,initial-scale=1">
      <title>EyeOnDriver / ADAR v2.0</title>
      <style>
        :root{
          --bg:#2b2b2b;
          --header:#333333;
          --accent:#ff6b00;
          --panel-left:#ff6b00;
          --card-bg:#ffffff;
          --muted:#6d6d6d;
          --success:#28a745;
          --warning:#ffc107;
          --font: 'Segoe UI', Roboto, Arial, sans-serif;
        }
        *{box-sizing:border-box}
        html,body{height:100%;margin:0;font-family:var(--font);background:linear-gradient(180deg,#1f1f1f,var(--bg));color:#111}
        .topbar{background:var(--header);padding:18px 26px;display:flex;align-items:center;gap:12px;box-shadow:0 2px 0 rgba(0,0,0,0.6)}
        .brand{font-weight:800;font-size:34px;color:#fff}
        .brand .muted{font-size:20px;color:var(--accent);margin-left:8px}
        .container{display:grid;grid-template-columns:300px 1fr 320px;gap:18px;padding:18px;align-items:start}
        .left-col{background:var(--panel-left);border-radius:12px;padding:16px;box-shadow:0 8px 24px rgba(0,0,0,0.45);min-height:calc(100vh - 130px)}
        .left-col .widget{background:var(--card-bg);border-radius:8px;padding:14px;margin-bottom:12px;border-left:6px solid var(--accent);box-shadow:0 4px 8px rgba(0,0,0,0.12)}
        .widget .label{font-size:13px;color:var(--muted);margin-bottom:6px;font-weight:700}
        .widget .value{font-size:34px;font-weight:800;color:#111}
        .widget.small{padding:10px}
        .video-card{background:#ececec;border-radius:12px;overflow:hidden;box-shadow:0 8px 30px rgba(0,0,0,0.45);display:flex;flex-direction:column;height:calc(100vh - 130px)}
        .video-head{padding:10px 14px;background:#efefef;border-bottom:1px solid rgba(0,0,0,0.06);font-weight:700;color:#444}
        .video-body{flex:1;background:#000;display:flex;align-items:center;justify-content:center;position:relative}
        .video-body img{width:100%;height:100%;object-fit:contain}
        .console{background:#111;border-top:6px solid #444;color:#5cff7a;padding:10px;font-family:Consolas,monospace;font-size:13px}
        .right-col{display:flex;flex-direction:column;gap:12px}
        .status-card{background:#f3f3f3;border-radius:10px;padding:16px;box-shadow:0 4px 12px rgba(0,0,0,0.12)}
        .status-card .title{font-weight:700;color:#333;margin-bottom:6px}
        .status-card .big{font-size:42px;font-weight:800;color:var(--success)}
        .status-card.gray .big{color:#222}
        .info{color:var(--muted);font-size:14px}
        .row{display:flex;justify-content:space-between;align-items:center}
        @media (max-width:1100px){.container{grid-template-columns:1fr;padding:12px}.left-col{min-height:auto}.video-card{height:420px}}
      </style>
    </head>
    <body>
      <div class="topbar">
        <div class="brand">EyeOnDriver <span class="muted">/ ADAR v2.0</span></div>
      </div>

      <div class="container">
        <div class="left-col">
          <div class="widget">
            <div class="label">Mean EAR (L + R)</div>
            <div id="ear-value" class="value">0.000</div>
          </div>
          <div class="widget">
            <div class="label">Eye State</div>
            <div id="eye-state" class="value" style="font-size:24px;color:#0b62ff">EYE_PRESENT</div>
          </div>
          <div class="widget">
            <div class="label">Head Position State</div>
            <div id="head-position" class="value" style="font-size:24px;color:#28a745">FACE_CENTRE</div>
          </div>
          <div class="widget small">
            <div class="label">Yawning Status</div>
            <div class="row">
              <div id="yawn-state" style="font-weight:700">NOT_YAWNING</div>
              <div>Count: <b id="yawn-count">0</b></div>
            </div>
            <div style="font-size:11px;color:#666;margin-top:4px">MAR: <span id="mar-value">0.000</span></div>
          </div>
        </div>

        <div class="video-card">
          <div class="video-head">VideoFeed</div>
          <div class="video-body">
            <img id="video-stream" src="/video_feed" alt="Live feed" onerror="this.src='/video_feed?t='+Date.now()">
          </div>
          <div class="console" id="console-log">System Initialized</div>
        </div>

        <div class="right-col">
          <div class="status-card">
            <div class="title">Safety Status</div>
            <div id="safety-status" class="big">SAFE</div>
          </div>
          <div class="status-card gray">
            <div class="title">Counter</div>
            <div id="drowsy-counter" class="big" style="font-size:32px;color:#222">0 Secs</div>
          </div>
          <div class="status-card gray">
            <div class="title">GPS Location</div>
            <div id="gps-status" class="info" style="color:#0b62ff;font-weight:600">Getting location...</div>
            <div id="gps-coords" class="info" style="font-size:11px;color:#888;margin-top:4px"></div>
          </div>
          <div class="status-card gray">
            <div class="title">SOS Status</div>
            <div id="sos-status" class="info" style="color:#0b62ff">Unpushed</div>
          </div>
        </div>
      </div>

      <script>
        function initGeolocation(){
          if(!navigator.geolocation){ 
            document.getElementById('gps-status').textContent = 'Geolocation not supported';
            return;
          }
          navigator.geolocation.getCurrentPosition(
            function(pos){
              const lat = pos.coords.latitude;
              const lon = pos.coords.longitude;
              const accuracy = pos.coords.accuracy;
              document.getElementById('gps-coords').textContent = `${lat.toFixed(6)}, ${lon.toFixed(6)} (±${Math.round(accuracy)}m)`;
              fetch(`/reverse_geocode?lat=${lat}&lon=${lon}`)
                .then(r=>r.json())
                .then(j=>{
                  if(j.error){
                    document.getElementById('gps-status').textContent = 'Reverse geocode failed';
                  } else {
                    const location = j.full_address || j.display_name || 'Unknown location';
                    document.getElementById('gps-status').textContent = location;
                  }
                }).catch(e=>{
                  document.getElementById('gps-status').textContent = 'Reverse geocode error';
                });
            }, 
            function(err){
              if(err.code === 1){
                document.getElementById('gps-status').textContent = '❌ Location permission denied';
              } else if(err.code === 2){
                document.getElementById('gps-status').textContent = '⚠️ Position unavailable';
              } else {
                document.getElementById('gps-status').textContent = 'GPS Error';
              }
            }, 
            { enableHighAccuracy: true, timeout: 15000, maximumAge: 0 }
          );
        }

        function updateData(){
          fetch('/data_feed').then(r=>r.json()).then(data=>{
            document.getElementById('ear-value').textContent = data.ear_value.toFixed(3);
            document.getElementById('eye-state').textContent = data.eye_state;
            
            const headPosEl = document.getElementById('head-position');
            headPosEl.textContent = data.head_position;
            if(data.head_position === 'FACE_CENTRE'){
              headPosEl.style.color = '#28a745';
            } else if(data.head_position === 'ALERT_ACTIVE'){
              headPosEl.style.color = '#d92b2b';
            } else {
              headPosEl.style.color = '#ffc107';
            }
            
            document.getElementById('yawn-state').textContent = data.yawn_state;
            document.getElementById('yawn-count').textContent = data.yawn_count;
            document.getElementById('mar-value').textContent = data.mar_value.toFixed(3);
            document.getElementById('drowsy-counter').textContent = data.drowsy_counter_secs + ' Secs';
            document.getElementById('console-log').textContent = data.console_log;
            document.getElementById('sos-status').textContent = data.sos_status;

            const yawnStateEl = document.getElementById('yawn-state');
            if(data.yawn_state === 'EXCESSIVE_YAWNING'){
              yawnStateEl.style.color = '#ffc107';
            } else if(data.yawn_state === 'YAWNING'){
              yawnStateEl.style.color = '#ff9800';
            } else {
              yawnStateEl.style.color = '#111';
            }

            if(data.gps_city){
              document.getElementById('gps-status').textContent = data.gps_city;
            }
            if(data.gps_coords){
              document.getElementById('gps-coords').textContent = data.gps_coords.lat.toFixed(6) + ', ' + data.gps_coords.lon.toFixed(6);
            }

            const safetyEl = document.getElementById('safety-status');
            safetyEl.textContent = data.safety_status || 'SAFE';
            if((data.safety_status||'').toUpperCase().includes('SAFE')){
              safetyEl.style.color = '#28a745';
            } else if((data.safety_status||'').toUpperCase().includes('WARNING')){
              safetyEl.style.color = '#ffc107';
            } else {
              safetyEl.style.color = '#d92b2b';
            }
          }).catch(e=>console.error(e));
        }

        window.addEventListener('load', function(){
          initGeolocation();
          setInterval(initGeolocation, 1000 * 60 * 2);
          setInterval(updateData, 300);
          updateData();
        });
      </script>
    </body>
    </html>
    """

@app.route('/video_feed')
def video_feed():
    """MJPEG stream of camera frames."""
    if cap is None or not cap.isOpened():
        logging.error("video_feed route called but camera not available")
        return make_response("❌ Camera not available. Check camera permissions.", 503)
    
    logging.info("Starting video feed stream...")
    return Response(process_video_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/data_feed')
def data_feed():
    """Return current telemetry as JSON."""
    state_copy = app_state.copy()
    state_copy["yawn_timestamps"] = list(app_state["yawn_timestamps"])
    return jsonify(state_copy)



@app.route('/reverse_geocode')
def reverse_geocode():
    """Reverse geocode lat/lon using Nominatim."""
    lat = request.args.get('lat', type=float)
    lon = request.args.get('lon', type=float)
    
    if lat is None or lon is None:
        return jsonify({"error": "missing lat/lon"}), 400
    
    try:
        url = "https://nominatim.openstreetmap.org/reverse"
        params = {"format": "jsonv2", "lat": lat, "lon": lon, "addressdetails": 1, "zoom": 18}
        headers = {"User-Agent": "EyeOnDriver/1.0"}
        resp = requests.get(url, params=params, headers=headers, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        address = data.get("address", {})
        
        address_parts = []
        if address.get("house_number"): address_parts.append(address["house_number"])
        if address.get("road"): address_parts.append(address["road"])
        if address.get("neighbourhood") or address.get("suburb"):
            address_parts.append(address.get("neighbourhood") or address.get("suburb"))
        city = address.get("city") or address.get("town") or address.get("village") or address.get("county") or ""
        if city: address_parts.append(city)
        if address.get("state"): address_parts.append(address["state"])
        if address.get("postcode"): address_parts.append(address["postcode"])
        if address.get("country"): address_parts.append(address["country"])
        
        full_address = ", ".join(address_parts) if address_parts else data.get("display_name", "Unknown")
        
        app_state["gps_city"] = full_address
        app_state["gps_coords"] = {"lat": lat, "lon": lon}
        app_state["gps_status"] = "Connected"
        
        return jsonify({"city": city, "full_address": full_address, "display_name": data.get("display_name", ""), "lat": lat, "lon": lon})
    except Exception as e:
        logging.exception("Reverse geocode failed")
        return jsonify({"error": "reverse geocode failed", "detail": str(e)}), 500

if __name__ == '__main__':
    print("=" * 60)
    print("🚗 EyeOnDriver v2.0")
    print("=" * 60)
    if cap:
        print(f"✅ Camera: index {CAMERA_INDEX}")
    else:
        print("❌ Camera NOT available")
    print(f"✅ EAR Threshold: {EAR_THRESHOLD}")
    print(f"✅ MAR Threshold: {MAR_THRESHOLD}")
    print(f"✅ Drowsy Limit: {DROWSY_TIME_LIMIT}s")
    print(f"✅ Yawn Limit: {YAWN_LIMIT}/min")
    print("\n🌐 Browser: http://127.0.0.1:5000")
    print("=" * 60)
    
    try:
        app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
    finally:
        if cap:
            cap.release()
        cv2.destroyAllWindows()
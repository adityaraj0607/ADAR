import cv2
import time
import math # Used for simulation
from flask import Flask, Response, jsonify

# --- Flask App Initialization ---
app = Flask(__name__)

# --- OpenCV & UI Configuration ---
# !!! Change this to the camera index that works for you (e.g., 0, 1, 2) !!!
CAMERA_INDEX = 0 
cap = cv2.VideoCapture(0)
DROWSY_THRESHOLD = 2.0  # seconds to trigger alert

# --- Global State Variables ---
# This is our central "database" that the dashboard will read
app_state = {
    "is_drowsy": False,
    "drowsy_start_time": None,
    "ear_value": 0.300,
    "eye_state": "EYE_PRESENT",
    "head_position": "FACE_CENTRE",
    "yawn_state": "NOT_YAWNING",
    "yawn_count": 0,
    "safety_status": "SAFE",
    "drowsy_counter_secs": 0,
    "gps_status": "Connected",
    "sos_status": "Unpushed",
    "console_log": "System Initialized. EyeOnDriver v2.0"
}

def process_video_frames():
    """
    Generator function to process video, update state, and stream raw frames.
    """
    global app_state  # Use the global state
    
    while True:
        success, frame = cap.read()
        if not success:
            print("Camera feed lost!")
            break
            
        # -----------------------------------------------------------------
        # !!! THIS IS WHERE YOUR REAL AI MODEL GOES !!!
        # -----------------------------------------------------------------
        # You would run your MediaPipe or OpenCV model here to get:
        # real_ear = model.get_ear(frame)
        # real_head_pose = model.get_head_pose(frame)
        # real_yawn = model.get_yawn(frame)
        #
        # For now, we just simulate the data
        
        # Simulate blinking EAR value
        app_state["ear_value"] = 0.28 + (math.sin(time.time() * 2) * 0.04)
        
        # Simulate keypress for drowsiness
        key = cv2.waitKey(1) & 0xFF
        if key == ord('d'): # Press 'd' in the *Python terminal window*
            if not app_state["is_drowsy"]:
                app_state["is_drowsy"] = True
                app_state["drowsy_start_time"] = time.time()
                app_state["console_log"] = "ALERT: Drowsiness detected!"
            else:
                app_state["is_drowsy"] = False
                app_state["drowsy_start_time"] = None
        # --- End of Simulation ---

        
        # --- 2. Update the Global State (The "Data") ---
        if app_state["is_drowsy"]:
            app_state["safety_status"] = "DROWSY"
            app_state["head_position"] = "FACE_DOWN" # Simulate
            
            duration = time.time() - app_state["drowsy_start_time"]
            app_state["drowsy_counter_secs"] = int(duration)
            
            if duration > DROWSY_THRESHOLD:
                # This is where you would send the serial command to ESP32
                pass
        else:
            app_state["safety_status"] = "SAFE"
            app_state["head_position"] = "FACE_CENTRE"
            app_state["drowsy_counter_secs"] = 0


        # --- 3. Stream the *RAW* Frame ---
        # We DON'T draw on the frame. The HTML/CSS does the UI.
        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

# --- Flask HTTP Routes ---

@app.route('/')
# ...existing code...
def index():
    """Serves the main HTML page with CSS and JavaScript."""
    return """
    <!doctype html>
    <html>
    <head>
        <meta charset="utf-8">
        <meta name="viewport" content="width=device-width,initial-scale=1">
        <title>EyeOnDriver — Neon Panel</title>
        <style>
            :root{
                --bg-dark:#071326;
                --bg-mid:#0b2233;
                --card:#0f2430;
                --muted:#9fb3c8;
                --accent1:#ff6b00;   /* orange */
                --accent2:#00ffd1;   /* teal */
                --accent3:#7c4dff;   /* violet */
                --safe:#3ee6a1;
                --danger:#ff4d6d;
                --glass:rgba(255,255,255,0.03);
                --glass-border:rgba(255,255,255,0.05);
                --radius:12px;
                --font: 'Segoe UI', Roboto, Arial, sans-serif;
            }

            /* Reset */
            *{box-sizing:border-box}
            html,body{height:100%;margin:0;background:
                radial-gradient(800px 400px at 10% 10%, rgba(124,77,255,0.04), transparent 8%),
                linear-gradient(180deg,var(--bg-dark), #051227);
                font-family:var(--font); color:#eaf7fb; -webkit-font-smoothing:antialiased;}

            /* sheen */
            @keyframes sheen {0%{background-position:-40% 0}50%{background-position:140% 0}100%{background-position:-40% 0}}
            .sheen{position:fixed;inset:0;pointer-events:none;background:
                linear-gradient(90deg, transparent 0%, rgba(255,255,255,0.02) 40%, rgba(255,255,255,0.03) 50%, rgba(255,255,255,0.02) 60%, transparent 100%);
                background-size:300% 100%;animation:sheen 16s linear infinite;opacity:0.7;z-index:0}

            /* Top header */
            .header{
                position:relative; z-index:2;
                display:flex;align-items:center;gap:18px;padding:20px 28px;margin:18px;border-radius:14px;
                background:linear-gradient(180deg, rgba(255,255,255,0.02), rgba(255,255,255,0.01));
                border:1px solid var(--glass-border);box-shadow:0 18px 40px rgba(2,6,23,0.6);backdrop-filter:blur(6px);
            }
            .brand{
                display:flex;align-items:center;gap:14px;
            }
            .logo{
                width:64px;height:64px;border-radius:14px;
                background:linear-gradient(135deg,var(--accent1),var(--accent3));
                display:flex;align-items:center;justify-content:center;color:#081016;font-weight:800;font-size:24px;
                box-shadow:0 12px 30px rgba(124,77,255,0.12);
            }
            .brand .title{font-size:24px;font-weight:800}
            .brand .subtitle{font-size:13px;color:var(--muted);margin-top:3px}

            .top-actions{margin-left:auto;display:flex;gap:10px;align-items:center}
            .chip{padding:8px 12px;border-radius:999px;background:var(--glass);border:1px solid var(--glass-border);color:var(--muted);font-size:13px;display:flex;gap:8px;align-items:center}
            .chip .dot{width:10px;height:10px;border-radius:50%;background:var(--accent2);box-shadow:0 6px 18px rgba(0,255,209,0.12)}

            /* Grid */
            .layout{position:relative; z-index:2;display:grid;grid-template-columns:320px 1fr 360px;gap:18px;padding:22px;margin:18px}
            
            /* Left panel (orange) */
            .left{
                background:linear-gradient(180deg, rgba(255,255,255,0.02), rgba(255,255,255,0.01));
                border-radius:var(--radius);padding:16px;border:1px solid var(--glass-border);
                box-shadow:0 18px 40px rgba(2,6,23,0.6);backdrop-filter:blur(6px);
                display:flex;flex-direction:column;gap:14px;
            }
            .left .panel-title{font-weight:800;color:#ffefd9;margin-bottom:6px}
            .stat{
                background:linear-gradient(180deg,#fff,#fff);color:#111;border-radius:10px;padding:12px;border-left:6px solid var(--accent1);
                display:flex;flex-direction:column;gap:6px;
            }
            .stat .label{font-size:12px;color:#666}
            .stat .value{font-weight:800;font-size:28px}

            /* Middle (video) */
            .video{
                background:linear-gradient(180deg, rgba(255,255,255,0.02), rgba(255,255,255,0.01));
                border-radius:var(--radius);overflow:hidden;border:1px solid var(--glass-border);box-shadow:0 26px 60px rgba(2,6,23,0.7);
                display:flex;flex-direction:column;height:calc(100vh - 210px);
            }
            .video .head{display:flex;align-items:center;justify-content:space-between;padding:12px 14px;border-bottom:1px solid rgba(255,255,255,0.02)}
            .video .head .title{font-weight:800}
            .video .body{flex:1;background:#000;display:flex;align-items:center;justify-content:center}
            .video img{width:100%;height:100%;object-fit:cover}

            /* Right */
            .right{display:flex;flex-direction:column;gap:14px}
            .card{
                background:linear-gradient(180deg, rgba(255,255,255,0.015), rgba(255,255,255,0.005));
                border-radius:12px;padding:14px;border:1px solid var(--glass-border);box-shadow:0 18px 40px rgba(2,6,23,0.55);
            }
            .card .title{font-weight:800;color:#eaf7fb}
            .big{font-size:36px;font-weight:900}
            .small{color:var(--muted);font-size:13px}

            .status-safe{color:var(--safe);text-shadow:0 10px 30px rgba(62,230,161,0.08)}
            .status-danger{color:var(--danger);text-shadow:0 10px 30px rgba(255,77,109,0.08)}

            /* Console */
            .console{height:150px;background:#061018;border-radius:10px;padding:10px;border:1px solid rgba(255,255,255,0.02);font-family:Consolas,monospace;color:#9ff9cf}

            /* small helpers */
            .row{display:flex;gap:12px;align-items:center}
            .muted{color:var(--muted)}

            @media (max-width:1100px){
                .layout{grid-template-columns:1fr; padding:12px}
                .video{height:420px}
            }
        </style>
    </head>
    <body>
        <div class="sheen"></div>

        <div class="header">
            <div class="brand">
                <div class="logo">E</div>
                <div>
                    <div class="title">EyeOnDriver</div>
                    <div class="subtitle">Multivarient v2.0 — Neon Panel</div>
                </div>
            </div>

            <div class="top-actions">
                <div class="chip"><div class="dot"></div><div id="gps-status-chip">GPS: Connected</div></div>
                <div class="chip" id="sos-status-chip">SOS: Unpushed</div>
                <div class="chip">Cam: 0</div>
            </div>
        </div>

        <div class="layout">
            <div class="left">
                <div class="panel-title">Driver Metrics</div>

                <div class="stat">
                    <div class="label">Mean EAR (L + R)</div>
                    <div class="value" id="ear-value">0.000</div>
                </div>

                <div class="stat">
                    <div class="label">Eye State</div>
                    <div class="value" id="eye-state">EYE_PRESENT</div>
                </div>

                <div class="stat">
                    <div class="label">Head Position</div>
                    <div class="value" id="head-position">FACE_CENTRE</div>
                </div>

                <div class="stat">
                    <div class="label">Yawning</div>
                    <div class="row" style="justify-content:space-between">
                        <div id="yawn-state">NOT_YAWNING</div><div>Count: <b id="yawn-count">0</b></div>
                    </div>
                </div>
            </div>

            <div class="video">
                <div class="head">
                    <div class="title">VideoFeed</div>
                    <div class="muted">FPS: <span id="fps">--</span></div>
                </div>
                <div class="body">
                    <img src="/video_feed" alt="Live feed">
                </div>
            </div>

            <div class="right">
                <div class="card">
                    <div class="title">Safety Status</div>
                    <div class="big" id="safety-status">SAFE</div>
                </div>

                <div class="card">
                    <div class="title">Counter</div>
                    <div class="big" id="drowsy-counter">0 Secs</div>
                </div>

                <div class="card">
                    <div class="title">GPS Status</div>
                    <div class="small" id="gps-status">Connected</div>
                </div>

                <div class="card">
                    <div class="title">SOS Status</div>
                    <div class="small" id="sos-status">Unpushed</div>
                </div>
            </div>
        </div>

        <div style="padding:0 22px 22px;z-index:2;position:relative">
            <div class="console" id="console-log">System Initialized. EyeOnDriver v2.0</div>
        </div>

        <script>
            // fetch and update UI
            let lastTS = 0;
            function updateData(){
                fetch('/data_feed').then(r=>r.json()).then(data=>{
                    document.getElementById('ear-value').textContent = data.ear_value.toFixed(3);
                    document.getElementById('eye-state').textContent = data.eye_state;
                    document.getElementById('head-position').textContent = data.head_position;
                    document.getElementById('yawn-state').textContent = data.yawn_state;
                    document.getElementById('yawn-count').textContent = data.yawn_count;
                    document.getElementById('drowsy-counter').textContent = data.drowsy_counter_secs + ' Secs';
                    document.getElementById('console-log').textContent = data.console_log;
                    document.getElementById('gps-status-chip').textContent = 'GPS: ' + data.gps_status;
                    document.getElementById('sos-status-chip').textContent = 'SOS: ' + data.sos_status;
                    document.getElementById('gps-status').textContent = data.gps_status;
                    document.getElementById('sos-status').textContent = data.sos_status;

                    const safetyEl = document.getElementById('safety-status');
                    safetyEl.textContent = data.safety_status;
                    if(data.safety_status && data.safety_status.toUpperCase().includes('SAFE')){
                        safetyEl.className = 'big status-safe';
                    } else {
                        safetyEl.className = 'big status-danger';
                    }

                    // fps approx
                    if(lastTS){
                        let dt = performance.now() - lastTS;
                        document.getElementById('fps').textContent = Math.round(1000/dt);
                    }
                    lastTS = performance.now();
                }).catch(e=>console.error(e));
            }
            setInterval(updateData,300);
            updateData();
        </script>
    </body>
    </html>
    """
# ...existing code...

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
    print("Starting Advanced Dashboard server...")
    print(f"Open your browser and go to http://127.0.0.1:5000")
    print("Press 'd' IN THIS TERMINAL (not the browser) to simulate drowsiness.")
    app.run(host='0.0.0.0', port=5000, debug=False)
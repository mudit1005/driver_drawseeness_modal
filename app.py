# ============================================================
#   FLASK BACKEND - Driver Drowsiness Detection
# ============================================================

from flask import Flask, render_template, Response, jsonify
import cv2
import dlib
import numpy as np
from scipy.spatial import distance
from imutils import face_utils
import threading
import time
import winsound
from ultralytics import YOLO

app = Flask(__name__)

# ============================================================
# Global State
# ============================================================
state = {
    "ear": 0.0,
    "mar": 0.0,
    "status": "Initializing...",
    "safety_score": 100,
    "blinks": 0,
    "yawns": 0,
    "phone_alerts": 0,
    "total_alerts": 0,
    "mode": "Day",
    "face_detected": False,
    "alerts": [],
    "drive_seconds": 0,
}

# ============================================================
# Load Models
# ============================================================
print("Loading models...")
detector  = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")
phone_model = YOLO("yolov8n.pt")

(lStart, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
(rStart, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]
(mStart, mEnd) = face_utils.FACIAL_LANDMARKS_IDXS["mouth"]
print("Models loaded!")

# ============================================================
# EAR & MAR
# ============================================================
def calculate_ear(eye):
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)

def calculate_mar(mouth):
    A = distance.euclidean(mouth[2],  mouth[10])
    B = distance.euclidean(mouth[4],  mouth[8])
    C = distance.euclidean(mouth[0],  mouth[6])
    return (A + B) / (2.0 * C)

# ============================================================
# Settings
# ============================================================
EAR_THRESHOLD  = 0.25
MAR_THRESHOLD  = 0.6
ALARM_FRAMES   = 20
YAWN_FRAMES    = 15
PHONE_CLASS_ID = 67

# ============================================================
# Camera Setup
# ============================================================
cap = None
for i in range(3):
    temp = cv2.VideoCapture(i, cv2.CAP_DSHOW)
    if temp.isOpened():
        cap = temp
        print(f"Camera found at index {i}")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        break
    temp.release()

if cap is None:
    print("No camera found!")
    cap = cv2.VideoCapture(0)

output_frame = None
lock = threading.Lock()

# ============================================================
# Alert Helper
# ============================================================
def add_alert(msg, level="warn"):
    state["alerts"].insert(0, {
        "msg": msg,
        "level": level,
        "time": time.strftime("%H:%M:%S")
    })
    state["alerts"] = state["alerts"][:10]
    state["total_alerts"] += 1

# ============================================================
# Process Frames
# ============================================================
def process_frames():
    global output_frame
    frame_counter = 0
    yawn_counter  = 0
    blink_start   = False
    alarm_on      = False
    start_time    = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        frame = cv2.flip(frame, 1)
        h, w  = frame.shape[:2]

        state["drive_seconds"] = int(time.time() - start_time)

        # Night vision
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        avg_brightness = cv2.mean(gray)[0]
        if avg_brightness < 80:
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            gray  = clahe.apply(gray)
            frame = cv2.convertScaleAbs(frame, alpha=2.0, beta=50)
            state["mode"] = "Night"
        else:
            state["mode"] = "Day"

        faces = detector(gray, 0)
        state["face_detected"] = len(faces) > 0

        for face in faces:
            shape    = predictor(gray, face)
            shape    = face_utils.shape_to_np(shape)
            leftEye  = shape[lStart:lEnd]
            rightEye = shape[rStart:rEnd]
            mouth    = shape[mStart:mEnd]

            leftEAR  = calculate_ear(leftEye)
            rightEAR = calculate_ear(rightEye)
            ear      = (leftEAR + rightEAR) / 2.0
            mar      = calculate_mar(mouth)

            state["ear"] = round(ear, 3)
            state["mar"] = round(mar, 3)

            # Draw eyes
            eye_color = (0, 255, 0) if ear > EAR_THRESHOLD else (0, 0, 255)
            cv2.drawContours(frame, [cv2.convexHull(leftEye)],  -1, eye_color, 2)
            cv2.drawContours(frame, [cv2.convexHull(rightEye)], -1, eye_color, 2)

            # Draw mouth
            mouth_color = (0, 255, 0) if mar < MAR_THRESHOLD else (0, 165, 255)
            cv2.drawContours(frame, [cv2.convexHull(mouth)], -1, mouth_color, 2)

            # Face box
            x1, y1, x2, y2 = face.left(), face.top(), face.right(), face.bottom()
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 200, 0), 2)

            # ── Drowsiness ──
            if ear < EAR_THRESHOLD:
                frame_counter += 1
                if not blink_start:
                    blink_start = True
                if frame_counter >= ALARM_FRAMES:
                    state["status"] = "DROWSY"
                    state["safety_score"] = max(0, state["safety_score"] - 1)
                    if not alarm_on:
                        alarm_on = True
                        add_alert("Drowsiness detected!", "danger")
                        def beep_drowsy():
                            for _ in range(3):
                                winsound.Beep(1000, 400)
                                time.sleep(0.1)
                        threading.Thread(target=beep_drowsy, daemon=True).start()
                    cv2.putText(frame, "DROWSY! WAKE UP!", (w//2-150, h//2),
                                cv2.FONT_HERSHEY_DUPLEX, 1.0, (0, 0, 255), 3)
            else:
                if blink_start and frame_counter > 0:
                    state["blinks"] += 1
                    blink_start = False
                frame_counter = 0
                alarm_on      = False
                state["status"] = "Awake"
                state["safety_score"] = min(100, state["safety_score"] + 0.005)

            # ── Yawning ──
            if mar > MAR_THRESHOLD:
                yawn_counter += 1
                if yawn_counter >= YAWN_FRAMES:
                    state["yawns"] += 1
                    state["safety_score"] = max(0, state["safety_score"] - 5)
                    add_alert("Yawning detected!", "warn")
                    def beep_yawn():
                        winsound.Beep(1500, 300)
                        time.sleep(0.1)
                        winsound.Beep(1500, 300)
                    threading.Thread(target=beep_yawn, daemon=True).start()
                    cv2.putText(frame, "YAWNING!", (10, h-40),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
                    yawn_counter = 0
            else:
                yawn_counter = 0

        # ── Phone detection ──
        results = phone_model(frame, verbose=False)
        for result in results:
            for box in result.boxes:
                if int(box.cls[0]) == PHONE_CLASS_ID:
                    state["phone_alerts"] += 1
                    state["safety_score"] = max(0, state["safety_score"] - 10)
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 255), 3)
                    cv2.putText(frame, "PHONE!", (x1, y1-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)
                    add_alert("Phone detected!", "danger")
                    threading.Thread(
                        target=lambda: winsound.Beep(2500, 400),
                        daemon=True).start()

        with lock:
            output_frame = frame.copy()

# ============================================================
# Flask Routes
# ============================================================
@app.route("/")
def index():
    return render_template("index.html")

def generate():
    global output_frame
    while True:
        with lock:
            if output_frame is None:
                continue
            _, buffer = cv2.imencode(".jpg", output_frame,
                                     [cv2.IMWRITE_JPEG_QUALITY, 75])
            frame_bytes = buffer.tobytes()
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n")
        time.sleep(0.033)

@app.route("/video_feed")
def video_feed():
    return Response(generate(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/stats")
def stats():
    s = state["drive_seconds"]
    drive_time = f"{s//3600:02d}:{(s%3600)//60:02d}:{s%60:02d}"
    return jsonify({
        "ear":           state["ear"],
        "mar":           state["mar"],
        "status":        state["status"],
        "safety_score":  int(state["safety_score"]),
        "blinks":        state["blinks"],
        "yawns":         state["yawns"],
        "phone_alerts":  state["phone_alerts"],
        "total_alerts":  state["total_alerts"],
        "mode":          state["mode"],
        "face_detected": state["face_detected"],
        "alerts":        state["alerts"][:5],
        "drive_time":    drive_time,
    })

# ============================================================
# Start
# ============================================================
if __name__ == "__main__":
    t = threading.Thread(target=process_frames, daemon=True)
    t.start()
    print("\nServer running at: http://127.0.0.1:5000\n")
    app.run(host="0.0.0.0", port=5000, debug=False)
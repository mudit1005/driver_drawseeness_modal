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

# Store the current driving information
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
    "drive_seconds": 0
}


# Load face landmark and YOLO models
print("Loading models...")

face_detector = dlib.get_frontal_face_detector()
landmark_predictor = dlib.shape_predictor(
    "shape_predictor_68_face_landmarks.dat"
)

phone_detector = YOLO("yolov8n.pt")

(left_eye_start, left_eye_end) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
(right_eye_start, right_eye_end) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]
(mouth_start, mouth_end) = face_utils.FACIAL_LANDMARKS_IDXS["mouth"]

print("Models loaded!")


# Calculate Eye Aspect Ratio
def calculate_ear(eye):
    vertical_1 = distance.euclidean(eye[1], eye[5])
    vertical_2 = distance.euclidean(eye[2], eye[4])
    horizontal = distance.euclidean(eye[0], eye[3])

    return (vertical_1 + vertical_2) / (2.0 * horizontal)


# Calculate Mouth Aspect Ratio
def calculate_mar(mouth):
    vertical_1 = distance.euclidean(mouth[2], mouth[10])
    vertical_2 = distance.euclidean(mouth[4], mouth[8])
    horizontal = distance.euclidean(mouth[0], mouth[6])

    return (vertical_1 + vertical_2) / (2.0 * horizontal)


# Detection settings
EAR_THRESHOLD = 0.25
MAR_THRESHOLD = 0.6

DROWSY_FRAMES = 20
YAWN_FRAMES = 15

PHONE_CLASS_ID = 67


# Try to find an available camera
camera = None

for camera_index in range(3):
    temp_camera = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)

    if temp_camera.isOpened():
        camera = temp_camera

        print(f"Camera found at index {camera_index}")

        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        camera.set(cv2.CAP_PROP_FPS, 30)
        camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        break

    temp_camera.release()


# If no camera was found, try the default camera
if camera is None:
    print("No camera found!")
    camera = cv2.VideoCapture(0)


output_frame = None
frame_lock = threading.Lock()


# Add a new alert to the alert list
def add_alert(message, level="warn"):
    alert = {
        "msg": message,
        "level": level,
        "time": time.strftime("%H:%M:%S")
    }

    state["alerts"].insert(0, alert)

    # Keep only the latest 10 alerts
    state["alerts"] = state["alerts"][:10]

    state["total_alerts"] += 1


# Main frame processing function
def process_frames():
    global output_frame

    drowsy_counter = 0
    yawn_counter = 0

    blink_started = False
    alarm_running = False

    start_time = time.time()

    while True:
        success, frame = camera.read()

        if not success:
            continue

        # Mirror the camera feed
        frame = cv2.flip(frame, 1)

        height, width = frame.shape[:2]

        # Calculate total driving time
        state["drive_seconds"] = int(time.time() - start_time)


        #Night Mode 

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        brightness = cv2.mean(gray)[0]

        if brightness < 80:
            clahe = cv2.createCLAHE(
                clipLimit=3.0,
                tileGridSize=(8, 8)
            )

            gray = clahe.apply(gray)

            frame = cv2.convertScaleAbs(
                frame,
                alpha=2.0,
                beta=50
            )

            state["mode"] = "Night"

        else:
            state["mode"] = "Day"


        # Face Detection

        faces = face_detector(gray, 0)

        state["face_detected"] = len(faces) > 0


        for face in faces:

            # Get facial landmarks
            shape = landmark_predictor(gray, face)
            shape = face_utils.shape_to_np(shape)

            left_eye = shape[left_eye_start:left_eye_end]
            right_eye = shape[right_eye_start:right_eye_end]
            mouth = shape[mouth_start:mouth_end]


            # Calculate EAR and MAR
            left_ear = calculate_ear(left_eye)
            right_ear = calculate_ear(right_eye)

            ear = (left_ear + right_ear) / 2.0
            mar = calculate_mar(mouth)

            state["ear"] = round(ear, 3)
            state["mar"] = round(mar, 3)


            # Draw eye contours
            if ear > EAR_THRESHOLD:
                eye_color = (0, 255, 0)
            else:
                eye_color = (0, 0, 255)

            cv2.drawContours(
                frame,
                [cv2.convexHull(left_eye)],
                -1,
                eye_color,
                2
            )

            cv2.drawContours(
                frame,
                [cv2.convexHull(right_eye)],
                -1,
                eye_color,
                2
            )


            # Draw mouth contour
            if mar < MAR_THRESHOLD:
                mouth_color = (0, 255, 0)
            else:
                mouth_color = (0, 165, 255)

            cv2.drawContours(
                frame,
                [cv2.convexHull(mouth)],
                -1,
                mouth_color,
                2
            )


            # Draw face rectangle
            x1 = face.left()
            y1 = face.top()
            x2 = face.right()
            y2 = face.bottom()

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (255, 200, 0),
                2
            )


            # Drowsiness Detection 

            if ear < EAR_THRESHOLD:

                drowsy_counter += 1

                if not blink_started:
                    blink_started = True


                if drowsy_counter >= DROWSY_FRAMES:

                    state["status"] = "DROWSY"

                    state["safety_score"] = max(
                        0,
                        state["safety_score"] - 1
                    )


                    if not alarm_running:

                        alarm_running = True

                        add_alert(
                            "Drowsiness detected!",
                            "danger"
                        )


                        def drowsiness_alarm():
                            for _ in range(3):
                                winsound.Beep(1000, 400)
                                time.sleep(0.1)


                        threading.Thread(
                            target=drowsiness_alarm,
                            daemon=True
                        ).start()


                    cv2.putText(
                        frame,
                        "DROWSY! WAKE UP!",
                        (width // 2 - 150, height // 2),
                        cv2.FONT_HERSHEY_DUPLEX,
                        1.0,
                        (0, 0, 255),
                        3
                    )


            else:

                # Eyes opened again, so count it as a blink
                if blink_started and drowsy_counter > 0:
                    state["blinks"] += 1
                    blink_started = False

                drowsy_counter = 0
                alarm_running = False

                state["status"] = "Awake"

                state["safety_score"] = min(
                    100,
                    state["safety_score"] + 0.005
                )


            #  Yawning Detection 

            if mar > MAR_THRESHOLD:

                yawn_counter += 1

                if yawn_counter >= YAWN_FRAMES:

                    state["yawns"] += 1

                    state["safety_score"] = max(
                        0,
                        state["safety_score"] - 5
                    )

                    add_alert(
                        "Yawning detected!",
                        "warn"
                    )


                    def yawn_alarm():
                        winsound.Beep(1500, 300)
                        time.sleep(0.1)
                        winsound.Beep(1500, 300)


                    threading.Thread(
                        target=yawn_alarm,
                        daemon=True
                    ).start()


                    cv2.putText(
                        frame,
                        "YAWNING!",
                        (10, height - 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 165, 255),
                        2
                    )

                    yawn_counter = 0

            else:
                yawn_counter = 0


        # Phone Detection

        results = phone_detector(
            frame,
            verbose=False
        )

        for result in results:

            for box in result.boxes:

                class_id = int(box.cls[0])

                if class_id == PHONE_CLASS_ID:

                    state["phone_alerts"] += 1

                    state["safety_score"] = max(
                        0,
                        state["safety_score"] - 10
                    )


                    x1, y1, x2, y2 = map(
                        int,
                        box.xyxy[0]
                    )

                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        (255, 0, 255),
                        3
                    )

                    cv2.putText(
                        frame,
                        "PHONE!",
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (255, 0, 255),
                        2
                    )


                    add_alert(
                        "Phone detected!",
                        "danger"
                    )


                    threading.Thread(
                        target=lambda: winsound.Beep(2500, 400),
                        daemon=True
                    ).start()


        # Save the latest processed frame
        with frame_lock:
            output_frame = frame.copy()


# Flask Routes 

@app.route("/")
def index():
    return render_template("index.html")


def generate_frames():
    global output_frame

    while True:

        with frame_lock:

            if output_frame is None:
                continue

            success, buffer = cv2.imencode(
                ".jpg",
                output_frame,
                [cv2.IMWRITE_JPEG_QUALITY, 75]
            )

            if not success:
                continue

            frame_bytes = buffer.tobytes()


        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + frame_bytes
            + b"\r\n"
        )

        time.sleep(0.033)


@app.route("/video_feed")
def video_feed():
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/stats")
def stats():

    seconds = state["drive_seconds"]

    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    remaining_seconds = seconds % 60

    drive_time = (
        f"{hours:02d}:"
        f"{minutes:02d}:"
        f"{remaining_seconds:02d}"
    )


    return jsonify({
        "ear": state["ear"],
        "mar": state["mar"],
        "status": state["status"],
        "safety_score": int(state["safety_score"]),
        "blinks": state["blinks"],
        "yawns": state["yawns"],
        "phone_alerts": state["phone_alerts"],
        "total_alerts": state["total_alerts"],
        "mode": state["mode"],
        "face_detected": state["face_detected"],
        "alerts": state["alerts"][:5],
        "drive_time": drive_time
    })


# Start Flask Server 

if __name__ == "__main__":

    processing_thread = threading.Thread(
        target=process_frames,
        daemon=True
    )

    processing_thread.start()

    print("\nServer running at: http://127.0.0.1:5000\n")

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False
    )
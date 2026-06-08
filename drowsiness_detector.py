# ============================================================
#   DRIVER DROWSINESS DETECTION SYSTEM
#   Beginner Friendly - Step by Step
#   By: Your Name
# ============================================================

# STEP 1: Import all libraries we need
import cv2                          # For webcam and video
import dlib                         # For face detection
import numpy as np                  # For math calculations
from scipy.spatial import distance  # To calculate eye distance
from imutils import face_utils      # Face landmark helper
import time                         # For timing
import pygame                       # For alarm sound
from ultralytics import YOLO

# Load YOLO model
phone_model = YOLO("yolov8n.pt")
PHONE_CLASS_ID = 67
# ============================================================
# STEP 2: Setup the Alarm Sound
# ============================================================
pygame.mixer.init()

def play_alarm():
    """Beep alarm - no sound file needed!"""
    import winsound
    winsound.Beep(2000, 300)
    winsound.Beep(2000, 300)
    winsound.Beep(2000, 300)

# ============================================================
# STEP 3: Eye Aspect Ratio (EAR) Calculation
#
# This is the MAIN logic. When eyes are:
#   - OPEN  → EAR is HIGH (around 0.3)
#   - CLOSED → EAR is LOW (around 0.1)
#
# If EAR stays LOW for too long = person is drowsy!
# ============================================================
def calculate_ear(eye):
    """
    Calculate how open or closed the eye is.
    eye = 6 landmark points around the eye
    """
    # Vertical distances (height of eye)
    A = distance.euclidean(eye[1], eye[5])  # Top-bottom (left side)
    B = distance.euclidean(eye[2], eye[4])  # Top-bottom (right side)

    # Horizontal distance (width of eye)
    C = distance.euclidean(eye[0], eye[3])  # Left corner to right corner

    # EAR Formula
    ear = (A + B) / (2.0 * C)
    return ear

def calculate_mar(mouth):
    """
    Calculate how open the mouth is.
    mouth = 20 landmark points around mouth
    """
    A = distance.euclidean(mouth[2],  mouth[10])
    B = distance.euclidean(mouth[4],  mouth[8])
    C = distance.euclidean(mouth[0],  mouth[6])
    mar = (A + B) / (2.0 * C)
    return mar


# Mouth landmarks
(mStart, mEnd) = face_utils.FACIAL_LANDMARKS_IDXS["mouth"]

MAR_THRESHOLD = 0.6   # Muh kitna khula = yawning
YAWN_FRAMES = 15      # Kitne frames tak khula rahe
yawn_counter = 0      # Yawning frame counter

# ============================================================
# STEP 4: Settings - You can change these!
# ============================================================
EAR_THRESHOLD = 0.25   # Below this value = eye is considered CLOSED
                        # Lower = less sensitive, Higher = more sensitive

ALARM_FRAMES = 20       # How many frames eyes must stay closed before alarm
                        # Lower = alarm triggers faster

# ============================================================
# STEP 5: Load Face Detection Models
# ============================================================
print("Loading face detector...")
detector = dlib.get_frontal_face_detector()  # Detects faces

print("Loading face landmark predictor...")
# Make sure this file is in the same folder as this script!
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

# Get the eye landmark indexes (68 total landmarks on face)
(lStart, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]   # Points 42-47
(rStart, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]  # Points 36-41

print("✅ Models loaded successfully!")

# ============================================================
# STEP 6: Start Webcam
# ============================================================
print("Starting webcam...")
cap = cv2.VideoCapture(0)  # 0 = default webcam, try 1 if not working

if not cap.isOpened():
    print("❌ ERROR: Cannot open webcam! Check your camera.")
    exit()

print("✅ Webcam started!")
print("\n📌 Press 'Q' to quit the program\n")

# ============================================================
# STEP 7: Variables to Track Drowsiness
# ============================================================
frame_counter = 0        # Counts how many frames eyes were closed
alarm_playing = False    # Is alarm currently playing?
total_blinks = 0         # Count total blinks
blink_start = False      # Track blink start

# ============================================================
# STEP 8: Main Loop - This runs every frame of the video
# ============================================================
while True:

    # Read one frame from webcam
    ret, frame = cap.read()

    if not ret:
        print("❌ Cannot read from webcam!")
        break

    # Flip frame (mirror effect - feels natural)
    frame = cv2.flip(frame, 1)

    # Get frame size for display
    h, w = frame.shape[:2]

    # Convert to grayscale (face detection works better)
    # Convert to grayscale (face detection works better)
    # Night Vision Enhancement
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Auto brightness check karo
    avg_brightness = cv2.mean(gray)[0]

    if avg_brightness < 80:  # Andhera hai
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
        frame = cv2.convertScaleAbs(frame, alpha=2.0, beta=50)
        cv2.putText(frame, "NIGHT MODE ON", (10, h - 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    else:
        cv2.putText(frame, "DAY MODE", (10, h - 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 100), 1)

    # Detect faces in the frame
    faces = detector(gray, 0)

    # --------------------------------------------------------
    # STEP 9: Process Each Face Found
    # --------------------------------------------------------
    if len(faces) == 0:
        # No face detected
        cv2.putText(frame, "NO FACE DETECTED", (w//2 - 120, h//2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)

    for face in faces:

        # Get 68 face landmark points
        shape = predictor(gray, face)
        shape = face_utils.shape_to_np(shape)  # Convert to numpy array

        # Extract left and right eye coordinates
        leftEye  = shape[lStart:lEnd]
        rightEye = shape[rStart:rEnd]

        # Mouth points
        mouth = shape[mStart:mEnd]
        mar = calculate_mar(mouth)

        # Draw mouth outline
        mouthHull = cv2.convexHull(mouth)
        mouth_color = (0, 255, 0) if mar < MAR_THRESHOLD else (0, 165, 255)
        cv2.drawContours(frame, [mouthHull], -1, mouth_color, 2)

        # Yawning Detection Logic
        if mar > MAR_THRESHOLD:
            yawn_counter += 1
            if yawn_counter >= YAWN_FRAMES:
                cv2.putText(frame, "YAWNING DETECTED!", (10, h - 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
                import winsound
                winsound.Beep(1500, 300)
        else:
            yawn_counter = 0

        # MAR value display
        cv2.putText(frame, f"MAR: {mar:.3f}", (w - 160, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)

        # Calculate EAR for both eyes
        leftEAR  = calculate_ear(leftEye)
        rightEAR = calculate_ear(rightEye)

        # Average EAR of both eyes
        ear = (leftEAR + rightEAR) / 2.0

        # Draw eye outlines on screen (green = open, red = closed)
        eye_color = (0, 255, 0) if ear > EAR_THRESHOLD else (0, 0, 255)

        leftEyeHull  = cv2.convexHull(leftEye)
        rightEyeHull = cv2.convexHull(rightEye)
        cv2.drawContours(frame, [leftEyeHull],  -1, eye_color, 2)
        cv2.drawContours(frame, [rightEyeHull], -1, eye_color, 2)

        # Draw face rectangle
        x1, y1, x2, y2 = face.left(), face.top(), face.right(), face.bottom()
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 200, 0), 2)

        # ----------------------------------------------------
        # STEP 10: Drowsiness Detection Logic
        # ----------------------------------------------------
        if ear < EAR_THRESHOLD:
            # Eyes are CLOSED - increment counter
            frame_counter += 1

            if not blink_start:
                blink_start = True

            # Check if eyes closed for too long
            if frame_counter >= ALARM_FRAMES:

                # DROWSY! Show warning
                if not alarm_playing:
                    play_alarm()
                    alarm_playing = True

                # Big red warning on screen
                overlay = frame.copy()
                cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 255), -1)
                cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)

                cv2.putText(frame, "⚠ DROWSY! WAKE UP!", (w//2 - 180, h//2 - 20),
                            cv2.FONT_HERSHEY_DUPLEX, 1.2, (255, 255, 255), 3)
                cv2.putText(frame, "PLEASE PULL OVER SAFELY", (w//2 - 170, h//2 + 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        else:
            # Eyes are OPEN
            if blink_start and frame_counter > 0:
                total_blinks += 1
                blink_start = False

            frame_counter  = 0
            alarm_playing  = False

        # ----------------------------------------------------
        # STEP 11: Show Information on Screen
        # ----------------------------------------------------

        # Status bar background
        cv2.rectangle(frame, (0, 0), (w, 90), (30, 30, 30), -1)

        # EAR Value
        ear_color = (0, 255, 100) if ear > EAR_THRESHOLD else (0, 80, 255)
        cv2.putText(frame, f"EAR: {ear:.3f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, ear_color, 2)

        # Status
        status = "AWAKE  ✓" if ear > EAR_THRESHOLD else "DROWSY !"
        status_color = (0, 255, 100) if ear > EAR_THRESHOLD else (0, 80, 255)
        cv2.putText(frame, f"Status: {status}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)

        # Blink count
        cv2.putText(frame, f"Blinks: {total_blinks}", (w - 160, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

        # Frame counter (eye closure duration)
        cv2.putText(frame, f"Closed: {frame_counter}/{ALARM_FRAMES}", (w - 200, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

        # Threshold line in EAR display
        cv2.putText(frame, f"Threshold: {EAR_THRESHOLD}", (10, h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
        


        # Phone Detection
        results = phone_model(frame, verbose=False)
        phone_detected = False

        for result in results:
            for box in result.boxes:
                if int(box.cls[0]) == PHONE_CLASS_ID:
                    phone_detected = True
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 255), 3)
                    cv2.putText(frame, "PHONE DETECTED!", (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)

        if phone_detected:
            import winsound
            winsound.Beep(2500, 400)
            cv2.putText(frame, "PUT DOWN YOUR PHONE!", (w//2 - 200, h - 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)
            

    # --------------------------------------------------------
    # STEP 12: Show the Frame
    # --------------------------------------------------------
    cv2.imshow("Driver Drowsiness Detection System", frame)

    # Press 'Q' to quit
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == ord('Q'):
        print("\n👋 Quitting... Goodbye!")
        break

# ============================================================
# STEP 13: Cleanup - Release resources
# ============================================================
cap.release()
cv2.destroyAllWindows()
pygame.mixer.quit()
print("✅ Program closed successfully.")
import cv2
import dlib
import numpy as np
from scipy.spatial import distance
from imutils import face_utils
import time
import pygame
from ultralytics import YOLO


# Load YOLO model for phone detection
phone_model = YOLO("yolov8n.pt")
PHONE_CLASS_ID = 67


# Initialize pygame for sound
pygame.mixer.init()


def play_alarm():
    """Play a simple beep alarm."""
    import winsound

    winsound.Beep(2000, 300)
    winsound.Beep(2000, 300)
    winsound.Beep(2000, 300)


def calculate_ear(eye):
    """
    Calculate the Eye Aspect Ratio.
    The eye contains 6 landmark points.
    """

    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])

    ear = (A + B) / (2.0 * C)

    return ear


def calculate_mar(mouth):
    """
    Calculate the Mouth Aspect Ratio.
    This value is used to detect yawning.
    """

    A = distance.euclidean(mouth[2], mouth[10])
    B = distance.euclidean(mouth[4], mouth[8])
    C = distance.euclidean(mouth[0], mouth[6])

    mar = (A + B) / (2.0 * C)

    return mar


# Mouth landmark indexes
(mStart, mEnd) = face_utils.FACIAL_LANDMARKS_IDXS["mouth"]

MAR_THRESHOLD = 0.6
YAWN_FRAMES = 15
yawn_counter = 0


# Drowsiness settings
EAR_THRESHOLD = 0.25
ALARM_FRAMES = 20


# Load dlib face detector and landmark predictor
print("Loading face detector...")
detector = dlib.get_frontal_face_detector()

print("Loading face landmark predictor...")
predictor = dlib.shape_predictor(
    "shape_predictor_68_face_landmarks.dat"
)

# Get eye landmark indexes
(lStart, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
(rStart, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]

print("Models loaded successfully!")


# Start webcam
print("Starting webcam...")
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Cannot open webcam! Check your camera.")
    exit()

print("Webcam started!")
print("\nPress 'Q' to quit the program\n")


# Variables used during detection
frame_counter = 0
alarm_playing = False
total_blinks = 0
blink_start = False


# Main video loop
while True:

    ret, frame = cap.read()

    if not ret:
        print("Cannot read from webcam!")
        break

    # Flip the frame so it behaves like a mirror
    frame = cv2.flip(frame, 1)

    h, w = frame.shape[:2]

    # Convert the frame to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Check the brightness of the frame
    avg_brightness = cv2.mean(gray)[0]

    if avg_brightness < 80:

        # Improve visibility in low-light conditions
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

        cv2.putText(
            frame,
            "NIGHT MODE ON",
            (10, h - 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

    else:

        cv2.putText(
            frame,
            "DAY MODE",
            (10, h - 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 100),
            1
        )


    # Detect faces
    faces = detector(gray, 0)

    if len(faces) == 0:

        cv2.putText(
            frame,
            "NO FACE DETECTED",
            (w // 2 - 120, h // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 165, 255),
            2
        )


    # Process every detected face
    for face in faces:

        # Get the 68 facial landmark points
        shape = predictor(gray, face)
        shape = face_utils.shape_to_np(shape)

        # Get eye coordinates
        leftEye = shape[lStart:lEnd]
        rightEye = shape[rStart:rEnd]

        # Get mouth coordinates
        mouth = shape[mStart:mEnd]

        mar = calculate_mar(mouth)


        # Draw mouth outline
        mouthHull = cv2.convexHull(mouth)

        if mar < MAR_THRESHOLD:
            mouth_color = (0, 255, 0)
        else:
            mouth_color = (0, 165, 255)

        cv2.drawContours(
            frame,
            [mouthHull],
            -1,
            mouth_color,
            2
        )


        # Yawning detection
        if mar > MAR_THRESHOLD:

            yawn_counter += 1

            if yawn_counter >= YAWN_FRAMES:

                cv2.putText(
                    frame,
                    "YAWNING DETECTED!",
                    (10, h - 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 165, 255),
                    2
                )

                import winsound
                winsound.Beep(1500, 300)

        else:
            yawn_counter = 0


        # Display MAR value
        cv2.putText(
            frame,
            f"MAR: {mar:.3f}",
            (w - 160, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (200, 200, 200),
            2
        )


        # Calculate EAR for both eyes
        leftEAR = calculate_ear(leftEye)
        rightEAR = calculate_ear(rightEye)

        ear = (leftEAR + rightEAR) / 2.0


        # Draw eye outlines
        if ear > EAR_THRESHOLD:
            eye_color = (0, 255, 0)
        else:
            eye_color = (0, 0, 255)

        leftEyeHull = cv2.convexHull(leftEye)
        rightEyeHull = cv2.convexHull(rightEye)

        cv2.drawContours(
            frame,
            [leftEyeHull],
            -1,
            eye_color,
            2
        )

        cv2.drawContours(
            frame,
            [rightEyeHull],
            -1,
            eye_color,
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


        # Drowsiness detection
        if ear < EAR_THRESHOLD:

            frame_counter += 1

            if not blink_start:
                blink_start = True


            # Eyes have been closed for too many frames
            if frame_counter >= ALARM_FRAMES:

                if not alarm_playing:
                    play_alarm()
                    alarm_playing = True


                # Add a transparent red overlay
                overlay = frame.copy()

                cv2.rectangle(
                    overlay,
                    (0, 0),
                    (w, h),
                    (0, 0, 255),
                    -1
                )

                cv2.addWeighted(
                    overlay,
                    0.3,
                    frame,
                    0.7,
                    0,
                    frame
                )


                cv2.putText(
                    frame,
                    "⚠ DROWSY! WAKE UP!",
                    (w // 2 - 180, h // 2 - 20),
                    cv2.FONT_HERSHEY_DUPLEX,
                    1.2,
                    (255, 255, 255),
                    3
                )

                cv2.putText(
                    frame,
                    "PLEASE PULL OVER SAFELY",
                    (w // 2 - 170, h // 2 + 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 0),
                    2
                )


        else:

            # Eyes are open again
            if blink_start and frame_counter > 0:
                total_blinks += 1
                blink_start = False

            frame_counter = 0
            alarm_playing = False


        # Information bar at the top
        cv2.rectangle(
            frame,
            (0, 0),
            (w, 90),
            (30, 30, 30),
            -1
        )


        # Display EAR value
        if ear > EAR_THRESHOLD:
            ear_color = (0, 255, 100)
        else:
            ear_color = (0, 80, 255)

        cv2.putText(
            frame,
            f"EAR: {ear:.3f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            ear_color,
            2
        )


        # Display current status
        if ear > EAR_THRESHOLD:
            status = "AWAKE  ✓"
            status_color = (0, 255, 100)
        else:
            status = "DROWSY !"
            status_color = (0, 80, 255)

        cv2.putText(
            frame,
            f"Status: {status}",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            status_color,
            2
        )


        # Blink count
        cv2.putText(
            frame,
            f"Blinks: {total_blinks}",
            (w - 160, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (200, 200, 200),
            2
        )


        # Number of frames eyes have been closed
        cv2.putText(
            frame,
            f"Closed: {frame_counter}/{ALARM_FRAMES}",
            (w - 200, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (200, 200, 200),
            2
        )


        # Show EAR threshold
        cv2.putText(
            frame,
            f"Threshold: {EAR_THRESHOLD}",
            (10, h - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (150, 150, 150),
            1
        )


    # Phone detection using YOLO
    results = phone_model(frame, verbose=False)

    phone_detected = False

    for result in results:

        for box in result.boxes:

            if int(box.cls[0]) == PHONE_CLASS_ID:

                phone_detected = True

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
                    "PHONE DETECTED!",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 0, 255),
                    2
                )


    # Show warning when phone is detected
    if phone_detected:

        import winsound
        winsound.Beep(2500, 400)

        cv2.putText(
            frame,
            "PUT DOWN YOUR PHONE!",
            (w // 2 - 200, h - 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 255),
            3
        )


    # Display the final processed frame
    cv2.imshow(
        "Driver Drowsiness Detection System",
        frame
    )


    # Press Q to exit
    key = cv2.waitKey(1) & 0xFF

    if key == ord("q") or key == ord("Q"):
        print("\nQuitting... Goodbye!")
        break


# Release resources
cap.release()
cv2.destroyAllWindows()
pygame.mixer.quit()

print("Program closed successfully.")
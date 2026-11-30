import cv2
import time
import joblib
import pygame
import pandas as pd
import mediapipe as mp
from scipy.spatial import distance
from ultralytics import YOLO

MODEL_PATH = "best_fatigue_model.pkl"
FEATURE_PATH = "fatigue_features.pkl"
BUZZER_PATH = "buzzer.mp3"

model = joblib.load(MODEL_PATH)
features = joblib.load(FEATURE_PATH)
yolo = YOLO("yolov8n.pt")

face_mesh = mp.solutions.face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True
)

pygame.mixer.init()
alarm_played = False

def play_alarm():
    global alarm_played
    if not alarm_played:
        pygame.mixer.music.load(BUZZER_PATH)
        pygame.mixer.music.play()
        alarm_played = True

def stop_alarm():
    global alarm_played
    pygame.mixer.music.stop()
    alarm_played = False

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH = [61, 291, 81, 178, 13, 14]

EAR_THRESHOLD = 0.23
MAR_THRESHOLD = 0.55
EYE_CLOSE_TIME = 1.5
BLINK_LIMIT = 5
FATIGUE_DISPLAY_TIME = 2

def calculate_ear(eye):
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])
    if C == 0:
        return 0
    return (A + B) / (2 * C)

def calculate_mar(mouth):
    A = distance.euclidean(mouth[2], mouth[3])
    B = distance.euclidean(mouth[4], mouth[5])
    C = distance.euclidean(mouth[0], mouth[1])
    if C == 0:
        return 0
    return (A + B) / (2 * C)

blink_count = 0
blink_started = False
eye_closed_start = None
yawn_count = 0
yawn_started = False
status = "ALERT"
reason = "Normal"
fatigue_start = None
fatigue_active = False
last_box = None
frame_count = 0

cap = cv2.VideoCapture(0)

print("Real-time fatigue monitoring started")
print("Press Q to stop")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    current_time = time.time()
    frame_count += 1
    EAR = 0
    MAR = 0
    eye_duration = 0

    # YOLO driver detection
    if frame_count % 5 == 0:
        small = cv2.resize(frame, (320, 240))
        results = yolo(small, conf=0.4, verbose=False)
        person_found = False

        for result in results:
            for box in result.boxes:
                if int(box.cls[0]) == 0:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    x1 = int(x1 * frame.shape[1] / 320)
                    x2 = int(x2 * frame.shape[1] / 320)
                    y1 = int(y1 * frame.shape[0] / 240)
                    y2 = int(y2 * frame.shape[0] / 240)
                    last_box = (x1, y1, x2, y2)
                    person_found = True
                    break
            if person_found:
                break

        if not person_found:
            last_box = None

    if last_box:
        x1, y1, x2, y2 = last_box
        color_box = (0, 0, 255) if status == "FATIGUED" else (0, 255, 0)

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            color_box,
            2
        )

        cv2.putText(
            frame,
            "Driver",
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color_box,
            2
        )

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = face_mesh.process(rgb)

    if result.multi_face_landmarks:
        landmarks = result.multi_face_landmarks[0]
        h, w, _ = frame.shape

        points = [
            (int(lm.x * w), int(lm.y * h))
            for lm in landmarks.landmark
        ]

        left_eye = [points[i] for i in LEFT_EYE]
        right_eye = [points[i] for i in RIGHT_EYE]
        mouth = [points[i] for i in MOUTH]

        EAR = (
            calculate_ear(left_eye)
            + calculate_ear(right_eye)
        ) / 2

        MAR = calculate_mar(mouth)

        # Blink detection
        if EAR < EAR_THRESHOLD:
            if not blink_started:
                blink_started = True
        else:
            if blink_started:
                blink_count += 1
                blink_started = False
                print("Blink detected:", blink_count)

        # Eye closure
        if EAR < EAR_THRESHOLD:
            if eye_closed_start is None:
                eye_closed_start = current_time
            eye_duration = current_time - eye_closed_start
        else:
            eye_closed_start = None
            eye_duration = 0

        # Yawn detection
        yawn_detected = False

        if MAR > MAR_THRESHOLD:
            if not yawn_started:
                yawn_count += 1
                yawn_started = True
                yawn_detected = True
                print("Yawn detected:", yawn_count)
        else:
            yawn_started = False

        input_data = pd.DataFrame(
            [[
                EAR,
                MAR,
                blink_count,
                eye_duration,
                yawn_count
            ]],
            columns=features
        )

        prediction = model.predict(input_data)[0]

        eye_fatigue = eye_duration >= EYE_CLOSE_TIME
        blink_fatigue = blink_count >= BLINK_LIMIT
        yawn_fatigue = yawn_detected
        ai_fatigue = prediction == 1

        fatigue = (
            eye_fatigue
            or blink_fatigue
            or yawn_fatigue
            or ai_fatigue
        )

        if fatigue and not fatigue_active:
            status = "FATIGUED"
            fatigue_active = True
            fatigue_start = current_time

            if eye_fatigue:
                reason = "Eye Closure"
            elif blink_fatigue:
                reason = "Frequent Blinking"
            elif yawn_fatigue:
                reason = "Yawning"
            else:
                reason = "AI Prediction"

            print("Fatigue detected:", reason)
            play_alarm()

        if fatigue_active:
            if current_time - fatigue_start >= FATIGUE_DISPLAY_TIME:
                status = "ALERT"
                reason = "Normal"
                fatigue_active = False
                fatigue_start = None

                blink_count = 0
                yawn_count = 0
                blink_started = False
                yawn_started = False
                eye_closed_start = None

                stop_alarm()
                print("Status returned to ALERT")

        for point in left_eye + right_eye:
            cv2.circle(
                frame,
                point,
                2,
                (0, 255, 0),
                -1
            )

        for point in mouth:
            cv2.circle(
                frame,
                point,
                2,
                (0, 0, 255),
                -1
            )

    color = (
        (0, 0, 255)
        if status == "FATIGUED"
        else (0, 255, 0)
    )

    cv2.putText(
        frame,
        f"EAR: {EAR:.2f}",
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"MAR: {MAR:.2f}",
        (20, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Blinks: {blink_count}",
        (20, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Yawns: {yawn_count}",
        (20, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Eye Closed: {eye_duration:.2f}s",
        (20, 150),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"STATUS: {status}",
        (20, 190),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        color,
        2
    )

    cv2.putText(
        frame,
        f"Reason: {reason}",
        (20, 230),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        color,
        2
    )

    cv2.imshow(
        "Driver Fatigue Monitoring",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

stop_alarm()
cap.release()
cv2.destroyAllWindows()
face_mesh.close()
pygame.mixer.quit()

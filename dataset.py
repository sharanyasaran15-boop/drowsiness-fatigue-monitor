import cv2
import mediapipe as mp
from scipy.spatial import distance
import csv
import os
import time

# -----------------------------------------
# DATASET FILE
# -----------------------------------------
DATASET_FILE = "fatigue_dataset.csv"

# -----------------------------------------
# LABEL SELECTION
# -----------------------------------------
print("\n===================================")
print(" DRIVER FATIGUE DATA COLLECTION")
print("===================================")
print("0 -> ALERT")
print("1 -> FATIGUED")

label = int(input("\nEnter label for current recording: "))

if label not in [0, 1]:
    print("Invalid label.")
    exit()

# -----------------------------------------
# MEDIAPIPE FACE MESH
# -----------------------------------------
mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# -----------------------------------------
# LANDMARK INDEXES
# -----------------------------------------
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

MOUTH = [61, 291, 81, 178, 13, 14]

# -----------------------------------------
# FUNCTIONS
# -----------------------------------------
def compute_EAR(eye):

    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])

    if C == 0:
        return 0

    ear = (A + B) / (2.0 * C)

    return ear


def compute_MAR(mouth):

    A = distance.euclidean(mouth[2], mouth[3])
    B = distance.euclidean(mouth[4], mouth[5])
    C = distance.euclidean(mouth[0], mouth[1])

    if C == 0:
        return 0

    mar = (A + B) / (2.0 * C)

    return mar


# -----------------------------------------
# CREATE CSV
# -----------------------------------------
file_exists = os.path.isfile(DATASET_FILE)

csv_file = open(
    DATASET_FILE,
    "a",
    newline=""
)

writer = csv.writer(csv_file)

if not file_exists:

    writer.writerow([
        "EAR",
        "MAR",
        "Blink_Count",
        "Eye_Closed_Duration",
        "Yawn_Count",
        "Label"
    ])

# -----------------------------------------
# VARIABLES
# -----------------------------------------
blink_count = 0

blink_started = False

eye_closed_start = None

eye_closed_duration = 0

yawn_count = 0

yawn_started = False

sample_count = 0

last_save_time = time.time()

BLINK_THRESHOLD = 0.20

YAWN_THRESHOLD = 0.55

# -----------------------------------------
# CAMERA
# -----------------------------------------
cap = cv2.VideoCapture(0)

print("\nData collection started...")
print("Press Q to stop recording.\n")

# -----------------------------------------
# MAIN LOOP
# -----------------------------------------
while True:

    ret, frame = cap.read()

    if not ret:
        print("Camera Error")
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    result = face_mesh.process(rgb)

    EAR = 0
    MAR = 0

    if result.multi_face_landmarks:

        for face_landmarks in result.multi_face_landmarks:

            h, w, _ = frame.shape

            points = []

            for lm in face_landmarks.landmark:

                px = int(lm.x * w)
                py = int(lm.y * h)

                points.append((px, py))

            # ---------------------------------
            # GET EYE AND MOUTH POINTS
            # ---------------------------------
            left_eye = [
                points[i]
                for i in LEFT_EYE
            ]

            right_eye = [
                points[i]
                for i in RIGHT_EYE
            ]

            mouth = [
                points[i]
                for i in MOUTH
            ]

            # ---------------------------------
            # EAR
            # ---------------------------------
            left_EAR = compute_EAR(left_eye)

            right_EAR = compute_EAR(right_eye)

            EAR = (
                left_EAR + right_EAR
            ) / 2

            # ---------------------------------
            # MAR
            # ---------------------------------
            MAR = compute_MAR(mouth)

            # ---------------------------------
            # BLINK DETECTION
            # ---------------------------------
            if EAR < BLINK_THRESHOLD:

                if not blink_started:

                    blink_started = True

            else:

                if blink_started:

                    blink_count += 1

                    blink_started = False

            # ---------------------------------
            # EYE CLOSED DURATION
            # ---------------------------------
            if EAR < BLINK_THRESHOLD:

                if eye_closed_start is None:

                    eye_closed_start = time.time()

                eye_closed_duration = (
                    time.time()
                    - eye_closed_start
                )

            else:

                eye_closed_start = None

                eye_closed_duration = 0

            # ---------------------------------
            # YAWN DETECTION
            # ---------------------------------
            if MAR > YAWN_THRESHOLD:

                if not yawn_started:

                    yawn_count += 1

                    yawn_started = True

            else:

                yawn_started = False

            # ---------------------------------
            # DRAW LANDMARK POINTS
            # ---------------------------------
            for p in left_eye + right_eye:

                cv2.circle(
                    frame,
                    p,
                    2,
                    (0, 255, 0),
                    -1
                )

            for p in mouth:

                cv2.circle(
                    frame,
                    p,
                    2,
                    (0, 0, 255),
                    -1
                )

            # ---------------------------------
            # SAVE SAMPLE EVERY 0.5 SECOND
            # ---------------------------------
            current_time = time.time()

            if (
                current_time
                - last_save_time
                >= 0.5
            ):

                writer.writerow([
                    round(EAR, 4),
                    round(MAR, 4),
                    blink_count,
                    round(
                        eye_closed_duration,
                        4
                    ),
                    yawn_count,
                    label
                ])

                csv_file.flush()

                sample_count += 1

                last_save_time = current_time

    # -----------------------------------------
    # DISPLAY INFORMATION
    # -----------------------------------------
    cv2.putText(
        frame,
        f"EAR: {EAR:.3f}",
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"MAR: {MAR:.3f}",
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
        f"Eye Closed: {eye_closed_duration:.2f}s",
        (20, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Yawns: {yawn_count}",
        (20, 150),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Samples: {sample_count}",
        (20, 180),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )

    status = (
        "ALERT"
        if label == 0
        else "FATIGUED"
    )

    cv2.putText(
        frame,
        f"Recording: {status}",
        (20, 220),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2
    )

    cv2.imshow(
        "Fatigue Dataset Collection",
        frame
    )

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

# -----------------------------------------
# RELEASE
# -----------------------------------------
cap.release()

cv2.destroyAllWindows()

csv_file.close()

face_mesh.close()

print("\n===================================")
print("DATA COLLECTION COMPLETED")
print("===================================")

print("Label:", label)

print("Samples Collected:", sample_count)

print("Dataset Saved:", DATASET_FILE)

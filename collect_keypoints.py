"""OPTIONAL: record your own webcam samples for a sign and ADD them to dataset/isl_keypoints.csv.
Useful because webcam photos look different from the downloaded dataset images.
Keys: r = start/stop recording, q = save and quit."""
import os
import cv2
import mediapipe as mp
import pandas as pd
from utils import extract_features, NUM_FEATURES

CSV = os.path.join("dataset", "isl_keypoints.csv")
label = input("Enter the sign label (e.g. A or 5): ").strip().upper()
os.makedirs("dataset", exist_ok=True)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise SystemExit("Camera could not be opened.")

rows, recording = [], False
mp_hands, mp_draw = mp.solutions.hands, mp.solutions.drawing_utils

with mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.6,
                    min_tracking_confidence=0.6) as hands:
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        feats = extract_features(result)
        if feats is not None:
            for hl in result.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, hl, mp_hands.HAND_CONNECTIONS)
            if recording:
                rows.append([*feats, label])

        frame = cv2.flip(frame, 1)
        status = "RECORDING" if recording else "paused (press r)"
        cv2.putText(frame, f"{label} | {status} | samples: {len(rows)}", (10, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("Collect keypoints", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("r"):
            recording = not recording
        elif key == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()

if rows:
    new = pd.DataFrame(rows, columns=[f"f{i}" for i in range(NUM_FEATURES)] + ["label"])
    if os.path.exists(CSV):
        new = pd.concat([pd.read_csv(CSV), new], ignore_index=True)
    new.to_csv(CSV, index=False)
    print(f"Added {len(rows)} samples for '{label}'. CSV now has {len(new)} rows.")
else:
    print("Nothing recorded.")


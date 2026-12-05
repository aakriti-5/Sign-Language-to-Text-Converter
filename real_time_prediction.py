"""Step 3: live webcam sign -> text.   Keys: q = quit, c = clear text, b = backspace, SPACE = add space"""
import sys
import pickle
from collections import deque
import cv2
import numpy as np
import mediapipe as mp
from tensorflow import keras
from utils import extract_features

model = keras.models.load_model("sign_language_model.keras")
with open("label_encoder.pkl", "rb") as f:
    encoder = pickle.load(f)          # labels come from training, not hardcoded

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils


def open_camera():
    backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if sys.platform.startswith("win") else [cv2.CAP_ANY]
    for index in (0, 1, 2):
        for backend in backends:
            cap = cv2.VideoCapture(index, backend)
            if cap.isOpened() and cap.read()[0]:
                print(f"Camera opened (index {index})")
                return cap
            cap.release()
    return None


cap = open_camera()
if cap is None:
    raise SystemExit("No camera found. Close Zoom/Teams/other apps and check Windows camera privacy settings.")

CONF_THRESHOLD = 0.80     # ignore low-confidence guesses
HOLD_FRAMES = 12          # a sign must be stable this long to be added to the text
recent = deque(maxlen=HOLD_FRAMES)
text, last_added, current = "", None, ""

with mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.6,
                    min_tracking_confidence=0.6) as hands:
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        # Process the UN-flipped frame (same orientation as the training images' hands)
        result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        feats = extract_features(result)

        if feats is not None:
            probs = model.predict(feats[None, :], verbose=0)[0]
            idx = int(np.argmax(probs))
            current = str(encoder.classes_[idx]) if probs[idx] >= CONF_THRESHOLD else ""
            conf = probs[idx]
            for hl in result.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, hl, mp_hands.HAND_CONNECTIONS)
        else:
            current, conf = "", 0.0
        recent.append(current)

        # Add letter once it has been stable, and not twice in a row until the hand leaves
        if current and len(recent) == HOLD_FRAMES and all(r == current for r in recent) and current != last_added:
            text += current
            last_added = current
        if not current:
            last_added = None

        frame = cv2.flip(frame, 1)  # mirror for display only, so text isn't mirrored
        cv2.putText(frame, f"Sign: {current or '-'} ({conf:.0%})" if feats is not None else "Show a sign",
                    (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, f"Text: {text}", (10, frame.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
        cv2.imshow("Sign Language to Text", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("c"):
            text = ""
        elif key == ord("b"):
            text = text[:-1]
        elif key == 32:
            text += " "

cap.release()
cv2.destroyAllWindows()

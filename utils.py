"""Shared feature extraction. Training and live prediction MUST use this same function."""
import numpy as np

NUM_HANDS = 2                        # ISL has many two-handed signs
NUM_FEATURES = NUM_HANDS * 21 * 2    # x,y per landmark -> 84


def extract_features(results):
    """Turn a MediaPipe Hands result into a fixed-size, position/scale-normalised vector.
    Returns None if no hand is found."""
    if not results.multi_hand_landmarks:
        return None

    hands = [np.array([[lm.x, lm.y] for lm in hl.landmark], dtype=np.float32)
             for hl in results.multi_hand_landmarks[:NUM_HANDS]]
    hands.sort(key=lambda p: p[0, 0])          # order hands left -> right by wrist x

    pts = np.concatenate(hands)                # (21*n, 2)
    pts = pts - pts[0]                         # origin = first wrist (removes position)
    scale = np.abs(pts).max()
    if scale > 0:
        pts = pts / scale                      # removes distance-from-camera / hand size

    out = np.zeros(NUM_FEATURES, dtype=np.float32)   # zero-pad if only one hand
    flat = pts.flatten()
    out[:len(flat)] = flat
    return out



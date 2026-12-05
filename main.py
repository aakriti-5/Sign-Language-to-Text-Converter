"""Step 1: dataset_images/<anything>/<label>/*.jpg  ->  dataset/isl_keypoints.csv
Also works if images are directly in dataset_images/<label>/*.jpg"""
import os
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from utils import extract_features, NUM_FEATURES

IMAGES_DIR = os.path.join("dataset", "Indian")
OUT_CSV = os.path.join("dataset", "isl_keypoints.csv")
EXTS = (".png", ".jpg", ".jpeg")

if not os.path.isdir(IMAGES_DIR):
    raise SystemExit(f"Folder '{IMAGES_DIR}' not found. Run this from the project folder.")
os.makedirs("dataset", exist_ok=True)

# Collect (path, label) where label = name of the folder that directly contains the image
samples = []
for root, _, files in os.walk(IMAGES_DIR):
    for f in files:
        if f.lower().endswith(EXTS):
            samples.append((os.path.join(root, f), os.path.basename(root)))
print(f"Found {len(samples)} images")

rows, failed = [], {}
# static_image_mode=True is REQUIRED for independent photos (False is for video streams)
with mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=2,
                              min_detection_confidence=0.4) as hands:
    for i, (path, label) in enumerate(samples, 1):
        img = cv2.imread(path)
        if img is None:
            failed[label] = failed.get(label, 0) + 1
            continue
        feats = extract_features(hands.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        if feats is None:
            failed[label] = failed.get(label, 0) + 1
            continue
        rows.append([*feats, label])
        if i % 500 == 0:
            print(f"  {i}/{len(samples)}")

if not rows:
    raise SystemExit("No hands detected in any image - check your images/folder structure.")

df = pd.DataFrame(rows, columns=[f"f{i}" for i in range(NUM_FEATURES)] + ["label"])
df.to_csv(OUT_CSV, index=False)

print(f"\nSaved {len(df)} samples to {OUT_CSV}")
print("Samples per class:\n", df["label"].value_counts().sort_index().to_string())
if failed:
    print("\nImages where no hand was detected, per class:", failed)


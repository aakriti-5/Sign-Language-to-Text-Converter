"""Step 2: train a classifier on dataset/isl_keypoints.csv"""
import os
import pickle
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

csv_path = os.path.join("dataset", "isl_keypoints.csv")
df = pd.read_csv(csv_path)
df["label"] = df["label"].astype(str)          # labels like "1","2" would otherwise become ints
print("Dataset shape:", df.shape)

counts = df["label"].value_counts()
too_few = counts[counts < 2]
if len(too_few):
    print("Dropping classes with <2 samples (can't stratify):", list(too_few.index))
    df = df[~df["label"].isin(too_few.index)]

X = df.drop("label", axis=1).values.astype("float32")
encoder = LabelEncoder()
y = encoder.fit_transform(df["label"].values)
n_classes = len(encoder.classes_)
print("Classes:", list(encoder.classes_))

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# Landmarks are a single static pose, not a time sequence -> a plain dense network is the right tool
model = keras.Sequential([
    layers.Input(shape=(X.shape[1],)),
    layers.Dense(256, activation="relu"),
    layers.BatchNormalization(),
    layers.Dropout(0.3),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(n_classes, activation="softmax"),
])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=100, batch_size=32,
          callbacks=[keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)])

loss, acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\nTest accuracy: {acc * 100:.2f}%")
pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
print(classification_report(y_test, pred, target_names=encoder.classes_, zero_division=0))

model.save("sign_language_model.keras")
with open("label_encoder.pkl", "wb") as f:
    pickle.dump(encoder, f)
print("Saved sign_language_model.keras and label_encoder.pkl")



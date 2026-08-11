"""
Paddy Leaf Fungal Disease Detection — Training Script
------------------------------------------------------
Run this ONCE on your own machine (not on the deployed server) to train
all 3 models and save them to the 'saved_models' folder.

The Streamlit app (app.py) then just LOADS these saved models instead
of retraining every time — this is what makes it possible to deploy
the app without uploading your (large) dataset anywhere.

Usage:
    python train.py

After this finishes, you'll have a 'saved_models' folder containing:
    rf_model.joblib
    xgb_model.joblib
    cnn_model.keras
    accuracies.json

Only THESE files (a few MB) need to be pushed to GitHub / deployed —
NOT your 'plant disease dataset' folder.
"""

import os
import json
from glob import glob

import cv2
import numpy as np
import joblib
from PIL import Image

import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from tensorflow.keras import layers, models
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DEFAULT_DATASET_PATH = os.path.join(BASE_DIR, "plant disease dataset")
DATASET_PATH = os.environ.get("DATASET_PATH", DEFAULT_DATASET_PATH)

SAVED_MODELS_DIR = os.path.join(BASE_DIR, "saved_models")
os.makedirs(SAVED_MODELS_DIR, exist_ok=True)


# ============================================================
# CLASS INFORMATION (must match app.py exactly)
# ============================================================

CLASS_TO_INDEX = {
    "Healthy Rice Leaf": 0,
    "Leaf Blast": 1,
    "Brown Spot": 2,
    "Leaf scald": 3,
    "Sheath Blight": 4
}


# ============================================================
# VANDER-STYLE FEATURE EXTRACTION (same as app.py)
# ============================================================

def extract_vander_features_from_array(img_bgr):
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256])
    hist = cv2.normalize(hist, hist).flatten()

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    mean_gray = float(np.mean(gray))
    std_gray = float(np.std(gray))

    b, g, r = cv2.split(img_bgr.astype(np.float32))
    ndvi = (g - r) / (g + r + 1e-6)
    ndvi_mean = float(np.mean(ndvi))
    ndvi_std = float(np.std(ndvi))

    return np.hstack([hist, mean_gray, std_gray, ndvi_mean, ndvi_std])


def extract_vander_features(pil_image):
    rgb = np.array(pil_image.convert("RGB"))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    bgr = cv2.resize(bgr, (128, 128))
    return extract_vander_features_from_array(bgr)


# ============================================================
# CNN ARCHITECTURE (same as app.py)
# ============================================================

def build_cnn(input_shape=(128, 128, 3), num_classes=5):
    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv2D(16, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.4),
        layers.Dense(num_classes, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model


# ============================================================
# DATASET LOADING (same as app.py, with progress prints)
# ============================================================

def load_dataset():
    X_features, y_features = [], []
    X_images, y_images = [], []
    extensions = ["*.jpg", "*.jpeg", "*.png"]

    for class_name, label in CLASS_TO_INDEX.items():
        folder = os.path.join(DATASET_PATH, class_name)

        if not os.path.isdir(folder):
            raise FileNotFoundError(
                f"Dataset folder not found: {folder}\n"
                "Check DATASET_PATH and your folder structure."
            )

        image_paths = []
        for extension in extensions:
            image_paths.extend(glob(os.path.join(folder, extension)))

        print(f"Loading '{class_name}': {len(image_paths)} images")

        for image_path in image_paths:
            try:
                image = Image.open(image_path).convert("RGB")
                X_features.append(extract_vander_features(image))
                y_features.append(label)
                X_images.append(np.array(image.resize((128, 128))))
                y_images.append(label)
            except Exception as error:
                print("  Skipping:", image_path, error)

    if len(X_features) == 0:
        raise ValueError(f"No images were found in:\n{DATASET_PATH}")

    return (
        np.array(X_features),
        np.array(y_features),
        np.array(X_images),
        np.array(y_images),
    )


# ============================================================
# MAIN TRAINING ROUTINE
# ============================================================

def main():
    print(f"Dataset path: {DATASET_PATH}")
    print("Loading dataset (this can take a while for a large dataset)...")

    X_features, y_features, X_images, y_images = load_dataset()
    print(f"Total samples loaded: {len(X_features)}")

    indices = np.arange(len(y_features))
    train_idx, test_idx = train_test_split(
        indices, test_size=0.20, random_state=42, stratify=y_features
    )

    Xf_train, Xf_test = X_features[train_idx], X_features[test_idx]
    yf_train, yf_test = y_features[train_idx], y_features[test_idx]
    Xi_train, Xi_test = X_images[train_idx], X_images[test_idx]
    yi_train, yi_test = y_images[train_idx], y_images[test_idx]

    num_classes = len(CLASS_TO_INDEX)

    # ---------------- Random Forest ----------------
    print("\nTraining Random Forest...")
    rf_model = RandomForestClassifier(
        n_estimators=100, max_depth=10, random_state=42, n_jobs=-1
    )
    rf_model.fit(Xf_train, yf_train)
    rf_accuracy = round(accuracy_score(yf_test, rf_model.predict(Xf_test)) * 100, 2)
    print(f"Random Forest accuracy: {rf_accuracy}%")

    # ---------------- XGBoost ----------------
    print("\nTraining XGBoost...")
    xgb_model = xgb.XGBClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        objective="multi:softmax", num_class=num_classes,
        eval_metric="mlogloss", random_state=42, n_jobs=-1, verbosity=0,
    )
    xgb_model.fit(Xf_train, yf_train)
    xgb_accuracy = round(accuracy_score(yf_test, xgb_model.predict(Xf_test)) * 100, 2)
    print(f"XGBoost accuracy: {xgb_accuracy}%")

    # ---------------- CNN ----------------
    print("\nTraining CNN...")
    Xi_train_n = Xi_train.astype("float32") / 255.0
    Xi_test_n = Xi_test.astype("float32") / 255.0
    yi_train_cat = to_categorical(yi_train, num_classes=num_classes)
    yi_test_cat = to_categorical(yi_test, num_classes=num_classes)

    cnn_model = build_cnn(input_shape=(128, 128, 3), num_classes=num_classes)
    early_stopping = EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)
    cnn_model.fit(
        Xi_train_n, yi_train_cat, validation_split=0.15,
        epochs=5, batch_size=32, callbacks=[early_stopping], verbose=1,
    )
    cnn_accuracy = round(cnn_model.evaluate(Xi_test_n, yi_test_cat, verbose=0)[1] * 100, 2)
    print(f"CNN accuracy: {cnn_accuracy}%")

    # ---------------- Save everything ----------------
    print("\nSaving models to:", SAVED_MODELS_DIR)

    joblib.dump(rf_model, os.path.join(SAVED_MODELS_DIR, "rf_model.joblib"))
    joblib.dump(xgb_model, os.path.join(SAVED_MODELS_DIR, "xgb_model.joblib"))
    cnn_model.save(os.path.join(SAVED_MODELS_DIR, "cnn_model.keras"))

    accuracies = {
        "VANDER + XGBoost": xgb_accuracy,
        "Random Forest": rf_accuracy,
        "CNN": cnn_accuracy,
    }
    with open(os.path.join(SAVED_MODELS_DIR, "accuracies.json"), "w") as f:
        json.dump(accuracies, f, indent=2)

    print("\nDone! Saved files:")
    for fname in os.listdir(SAVED_MODELS_DIR):
        fpath = os.path.join(SAVED_MODELS_DIR, fname)
        size_mb = os.path.getsize(fpath) / (1024 * 1024)
        print(f"  {fname}  ({size_mb:.2f} MB)")

    print(
        "\nNext step: push 'app.py', 'requirements.txt', and the "
        "'saved_models' folder to GitHub — do NOT push the "
        "'plant disease dataset' folder."
    )


if __name__ == "__main__":
    main()
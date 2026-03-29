"""
Radar Aircraft Classifier — Flask Backend
==========================================
Run:
    pip install flask tensorflow pillow numpy
    python app.py

Then open: http://localhost:8000
Place radar.weights.h5 and class_names.json in the same folder.
"""

# ==========================================
# IMPORTS
# ==========================================
import os
import io
import json
import numpy as np

from PIL import Image
from flask import Flask, request, jsonify, send_from_directory

import tensorflow as tf
from tensorflow.keras import layers, models, Input

# ==========================================
# INITIALIZATION & CONFIGURATION
# ==========================================
app = Flask(__name__, static_folder="static")

BASE = os.path.dirname(__file__)
CLASS_NAMES_PATH = os.path.join(BASE, "class_names.json")
WEIGHTS_PATH = os.path.join(BASE, "radar.weights.h5")

TARGET_SIZE = (128, 128)

# ==========================================
# MODEL ARCHITECTURE & WEIGHTS
# ==========================================
print("Building model architecture and loading weights...")

# Recreated EXACTLY from the Colab model.summary()
model = models.Sequential([
    Input(shape=(TARGET_SIZE[0], TARGET_SIZE[1], 1)),
    layers.Rescaling(1./255),
    
    # Block 1
    layers.Conv2D(32, (3, 3), padding='same'),
    layers.BatchNormalization(),
    layers.Activation('relu'),
    layers.MaxPooling2D((2, 2)),
    
    # Block 2
    layers.Conv2D(64, (3, 3), padding='same'),
    layers.BatchNormalization(),
    layers.Activation('relu'),
    layers.MaxPooling2D((2, 2)),
    
    # Block 3 (Using Separable Convolutions)
    layers.SeparableConv2D(128, (3, 3), padding='same'),
    layers.BatchNormalization(),
    layers.Activation('relu'),
    layers.MaxPooling2D((2, 2)),
    
    # Block 4
    layers.SeparableConv2D(256, (3, 3), padding='same'),
    layers.BatchNormalization(),
    layers.Activation('relu'),
    layers.MaxPooling2D((2, 2)),
    
    # Classification Head (Global Average Pooling instead of Flatten)
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(3, activation='softmax')
])

# Load the weights into the architecture
model.load_weights(WEIGHTS_PATH)
print("Model and weights loaded successfully.")

# Load class names
with open(CLASS_NAMES_PATH) as f:
    CLASS_NAMES = json.load(f)
print(f"Model loaded. Classes: {CLASS_NAMES}")


# ==========================================
# METADATA DICTIONARY
# ==========================================
CLASS_META = {
    "A320": {
        "label": "Airbus A320",
        "subtitle": "Commercial Airliner",
        "description": "Large civilian jet. Strong, sharp radar return with high cross-section.",
        "icon": "✈",
        "threat": "None",
        "threat_level": 0,
    },
    "SU57": {
        "label": "Sukhoi SU-57",
        "subtitle": "5th-Gen Stealth Fighter",
        "description": "Advanced stealth fighter. Diffuse, low-intensity radar signature by design.",
        "icon": "⚔",
        "threat": "High",
        "threat_level": 3,
    },
    "Quadcopter": {
        "label": "Quadcopter Drone",
        "subtitle": "Consumer / Military UAV",
        "description": "Small unmanned aerial vehicle. Tiny, sharp pinprick signature.",
        "icon": "◈",
        "threat": "Medium",
        "threat_level": 2,
    },
}

# ==========================================
# HELPER FUNCTIONS
# ==========================================
def preprocess_image(file_bytes):
    """
    Load image bytes → grayscale 128×128 float32 tensor (1, 128, 128, 1).
    Handles both true grayscale PNGs (from our generator) and
    RGB/RGBA images (e.g. screenshots, uploads from other sources).
    """
    img = Image.open(io.BytesIO(file_bytes)).convert("L")   # force grayscale
    img = img.resize(TARGET_SIZE, Image.LANCZOS)
    
    arr = np.array(img, dtype=np.float32)                   # (128, 128)
    arr = arr[np.newaxis, :, :, np.newaxis]                 # (1, 128, 128, 1)
    
    return arr


# ==========================================
# FLASK ROUTES
# ==========================================
@app.route("/")
def index():
    return send_from_directory("static", "index.html")
@app.route("/intel")
def intel():
    return send_from_directory("static", "intel.html")

@app.route("/playback")
def playback():
    return send_from_directory("static", "playback.html")
@app.route("/classify", methods=["POST"])
def classify():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]
    
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    try:
        # Process image and predict
        img_bytes = file.read()
        tensor    = preprocess_image(img_bytes)
        preds     = model.predict(tensor, verbose=0)[0]      # shape: (3,)

        results = []
        for i, name in enumerate(CLASS_NAMES):
            meta = CLASS_META.get(name, {})
            results.append({
                "class":        name,
                "label":        meta.get("label", name),
                "subtitle":     meta.get("subtitle", ""),
                "description":  meta.get("description", ""),
                "icon":         meta.get("icon", "?"),
                "threat":       meta.get("threat", "Unknown"),
                "threat_level": meta.get("threat_level", 0),
                "confidence":   round(float(preds[i]) * 100, 2),
            })

        # Sort results by highest confidence
        results.sort(key=lambda x: x["confidence"], reverse=True)
        top = results[0]

        return jsonify({
            "predicted_class": top["class"],
            "predicted_label": top["label"],
            "confidence":      top["confidence"],
            "results":         results,
            "status":          "ok",
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/health")
def health():
    return jsonify({
        "status": "ok", 
        "classes": CLASS_NAMES, 
        "model": "RadarCNN_v2"
    })


# ==========================================
# SERVER EXECUTION
# ==========================================
if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=8000)
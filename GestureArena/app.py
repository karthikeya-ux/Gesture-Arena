"""
GestureArena - play Rock-Paper-Scissors against the computer with your webcam.
Flask backend + TensorFlow Lite gesture classifier (MobileNetV2 transfer learning).

    python train_model.py     # once: creates model/rps.tflite
    python app.py             # open http://127.0.0.1:5000
"""
import io
import os
import random

import numpy as np
from flask import Flask, jsonify, render_template, request
from PIL import Image, UnidentifiedImageError

try:
    import tensorflow as tf
    Interpreter = tf.lite.Interpreter
except ImportError:
    from tflite_runtime.interpreter import Interpreter

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE, "model", "rps.tflite")
LABELS_PATH = os.path.join(BASE, "model", "labels.txt")

IMG_SIZE = (160, 160)
ALLOWED = {"jpg", "jpeg", "png"}
MAX_MB = 5
MIN_CONFIDENCE = 0.60                       # below this the gesture is "unclear"
BEATS = {"rock": "scissors", "scissors": "paper", "paper": "rock"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_MB * 1024 * 1024

if not (os.path.exists(MODEL_PATH) and os.path.exists(LABELS_PATH)):
    raise SystemExit("Model not found in model/. Run `python train_model.py` first (see README.md).")

with open(LABELS_PATH) as f:
    LABELS = [line.strip() for line in f if line.strip()]

interpreter = Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()
INPUT = interpreter.get_input_details()[0]
OUTPUT = interpreter.get_output_details()[0]


# -------------------------------------------------------------- helpers
def read_image():
    """Return (PIL image, error message)."""
    if "image" not in request.files:
        return None, "No image was sent."
    file = request.files["image"]
    name = file.filename or ""
    if "." not in name or name.rsplit(".", 1)[1].lower() not in ALLOWED:
        return None, "Only JPG, JPEG and PNG images are allowed."
    try:
        return Image.open(io.BytesIO(file.read())).convert("RGB"), None
    except (UnidentifiedImageError, OSError):
        return None, "The file is not a valid image."


def classify(img):
    arr = np.asarray(img.resize(IMG_SIZE), dtype=np.float32)[None, ...]
    interpreter.set_tensor(INPUT["index"], arr)
    interpreter.invoke()
    probs = interpreter.get_tensor(OUTPUT["index"])[0]
    best = int(np.argmax(probs))
    return {
        "gesture": LABELS[best],
        "confidence": round(float(probs[best]) * 100, 1),
        "clear": bool(probs[best] >= MIN_CONFIDENCE),
        "probabilities": {LABELS[i]: round(float(p) * 100, 1) for i, p in enumerate(probs)},
    }


def judge(player, computer):
    if player == computer:
        return "draw"
    return "win" if BEATS[player] == computer else "lose"


# --------------------------------------------------------------- routes
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/predict", methods=["POST"])
def api_predict():
    img, error = read_image()
    if error:
        return jsonify({"error": error}), 400
    return jsonify(classify(img))


@app.route("/api/play", methods=["POST"])
def api_play():
    img, error = read_image()
    if error:
        return jsonify({"error": error}), 400
    result = classify(img)
    if not result["clear"]:
        result["message"] = "Gesture not clear. Hold your hand in the middle against a plain background and try again."
        return jsonify(result)
    computer = random.choice(list(BEATS))
    result.update({"computer": computer, "outcome": judge(result["gesture"], computer)})
    return jsonify(result)


@app.route("/about")
def about():
    return render_template("about.html", labels=LABELS)


@app.errorhandler(413)
def too_large(_):
    return jsonify({"error": f"Image too large (maximum {MAX_MB} MB)."}), 413


if __name__ == "__main__":
    app.run(debug=False)

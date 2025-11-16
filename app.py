# app.py
import io
import numpy as np
from PIL import Image, UnidentifiedImageError
from flask import Flask, request, jsonify
import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input as eff_preprocess
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Input
from tensorflow.keras.models import Model

# ---- Config ----
IMG_SIZE = 224
NUM_CLASSES = 8
CLASS_NAMES = [
    'Actinic Keratosis', 'Basal Cell Carcinoma', 'Dermatofibroma', 'Nevus',
    'Pigmented Benign Keratosis', 'Seborrheic Keratosis',
    'Squamous Cell Carcinoma', 'Vascular Lesion'
]
WEIGHTS_PATH = None  # Optional: path to your fine-tuned weights

# ---- Build model ----
def build_model(num_classes=NUM_CLASSES, weights_path=None):
    inp = Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="image_input")
    backbone = EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_tensor=inp,
        pooling=None  # we'll add pooling manually
    )
    x = GlobalAveragePooling2D(name="gap")(backbone.output)
    # Explicitly set units to avoid Keras 3 shape issues
    out = Dense(units=num_classes, activation="softmax", name="predictions")(x)
    model = Model(inputs=backbone.input, outputs=out)

    if weights_path:
        model.load_weights(weights_path)

    # Warm up (optional for faster first prediction)
    _ = model.predict(np.zeros((1, IMG_SIZE, IMG_SIZE, 3), dtype=np.float32), verbose=0)
    return model

# ---- Initialize Flask app and model ----
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 8 * 1024 * 1024  # 8 MB limit
model = build_model(num_classes=NUM_CLASSES, weights_path=WEIGHTS_PATH)

# ---- Image preprocessing ----
def preprocess_pil(img: Image.Image, img_size=IMG_SIZE):
    img = img.convert("RGB").resize((img_size, img_size))
    arr = np.array(img).astype(np.float32)
    arr = eff_preprocess(arr)
    arr = np.expand_dims(arr, axis=0)
    return arr

def preprocess_bytes(image_bytes: bytes, img_size=IMG_SIZE):
    img = Image.open(io.BytesIO(image_bytes))
    return preprocess_pil(img, img_size)

# ---- Prediction utility ----
def predict_from_input(image_input):
    if isinstance(image_input, str):
        pil = Image.open(image_input)
        x = preprocess_pil(pil)
    elif isinstance(image_input, Image.Image):
        x = preprocess_pil(image_input)
    elif isinstance(image_input, (bytes, bytearray)):
        x = preprocess_bytes(image_input)
    else:
        try:
            stream = image_input.stream
            data = stream.read()
            x = preprocess_bytes(data)
        except Exception:
            raise ValueError("Unsupported input type for prediction.")

    preds = model.predict(x, verbose=0)
    probs = preds[0].astype(float).tolist()
    top_idx = int(np.argmax(probs))
    return {
        "label": CLASS_NAMES[top_idx],
        "confidence": probs[top_idx],
        "scores": {cls: float(probs[i]) for i, cls in enumerate(CLASS_NAMES)}
    }

# ---- Flask endpoint ----
@app.route("/predict", methods=["POST"])
def predict_route():
    if "image" not in request.files:
        return jsonify({"error": "No image file uploaded; use form-data with key 'image'"}), 400

    file = request.files["image"]
    try:
        data = file.read()
        if not data:
            return jsonify({"error": "Uploaded file is empty"}), 400

        result = predict_from_input(data)
        return jsonify(result)
    except UnidentifiedImageError:
        return jsonify({"error": "Invalid image format"}), 400
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ---- Start app ----
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=True, threaded=False)

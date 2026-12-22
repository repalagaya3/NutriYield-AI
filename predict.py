import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

MODEL_PATH = Path("models/mobilenetv2_groundnut.keras")
CLASSES_PATH = Path("models/class_names.json")
IMG_SIZE = (224, 224)

# Reference kernel weight ranges observed from your dataset Excel files
GRADE_METADATA = {
    "Grade1": {
        "label": "Grade 1 (Premium Large Kernels)",
        "weight_range": "3.50 g – 3.65 g / sample",
        "quality_note": "High kernel density, uniform size, optimal for export and direct roasting."
    },
    "Grade2": {
        "label": "Grade 2 (Standard Medium Kernels)",
        "weight_range": "2.85 g – 3.15 g / sample",
        "quality_note": "Moderate kernel size, suitable for commercial food processing and oil extraction."
    },
    "Grade3": {
        "label": "Grade 3 (Small / Undersized Kernels)",
        "weight_range": "1.45 g – 1.70 g / sample",
        "quality_note": "Lower kernel mass; best suited for oil crushing or secondary feed processing."
    }
}

_model = None
_class_names = None

def _load_artifacts():
    global _model, _class_names
    if _class_names is None:
        with open(CLASSES_PATH, "r") as f:
            _class_names = json.load(f)
    if _model is None:
        # safe_mode=False allows loading the Lambda(preprocess_input) layer saved in Keras 3
        _model = tf.keras.models.load_model(
            MODEL_PATH,
            custom_objects={"preprocess_input": preprocess_input},
            safe_mode=False
        )
    return _model, _class_names

def predict_groundnut_image(image_path):
    """
    Takes a file path to an uploaded groundnut image, applies EXIF orientation fix
    and resizing, runs MobileNetV2 inference, and returns a structured result dict.
    """
    model, class_names = _load_artifacts()

    with Image.open(image_path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        img = img.resize(IMG_SIZE)
        img_array = np.array(img, dtype=np.float32)

    batch_tensor = np.expand_dims(img_array, axis=0)
    preds = model.predict(batch_tensor, verbose=0)[0]

    best_idx = int(np.argmax(preds))
    predicted_class = class_names[best_idx]
    confidence = round(float(preds[best_idx]) * 100, 2)

    probabilities = {
        class_names[i]: round(float(preds[i]) * 100, 2)
        for i in range(len(class_names))
    }

    meta = GRADE_METADATA.get(predicted_class, {})
    return {
        "predicted_class": predicted_class,
        "confidence": confidence,
        "probabilities": probabilities,
        "label": meta.get("label", predicted_class),
        "weight_range": meta.get("weight_range", "N/A"),
        "quality_note": meta.get("quality_note", "")
    }
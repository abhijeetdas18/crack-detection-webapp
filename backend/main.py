from pathlib import Path
from typing import Dict, Any
import io
import os

import numpy as np
from PIL import Image, UnidentifiedImageError
from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

# Use the same tf_keras API used when the models were saved in the notebook.
try:
    import tf_keras
except ImportError as exc:
    raise RuntimeError(
        "tf-keras is missing. Install dependencies with: pip install -r requirements.txt"
    ) from exc

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
MODEL_DIR = BASE_DIR / "models"

MODEL_PATHS = {
    "custom_cnn": MODEL_DIR / "custom_cnn_crack_detection.keras",
    "mobilenetv2": MODEL_DIR / "mobilenetv2_crack_detection.keras",
}
CLASS_NAMES = ["No Crack", "Crack"]
IMAGE_SIZE = (224, 224)

app = FastAPI(
    title="Crack Detection API",
    description="Predict whether an uploaded surface image contains a crack.",
    version="1.0.0",
)

# The frontend is served by this same FastAPI application.
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

models: Dict[str, Any] = {}
model_load_errors: Dict[str, str] = {}


def load_models() -> None:
    """Load both trained models once when the API starts."""
    for model_name, model_path in MODEL_PATHS.items():
        if not model_path.exists():
            model_load_errors[model_name] = f"Model file not found: {model_path.name}"
            continue

        try:
            if model_name == "mobilenetv2":
                import tensorflow_hub as hub
                loaded_model = tf_keras.models.load_model(
                    str(model_path),
                    custom_objects={"KerasLayer": hub.KerasLayer},
                    compile=False,
                )
            else:
                loaded_model = tf_keras.models.load_model(
                    str(model_path),
                    compile=False,
                )

            models[model_name] = loaded_model
            print(f"[OK] Loaded {model_name}")
        except Exception as exc:
            model_load_errors[model_name] = str(exc)
            print(f"[ERROR] Could not load {model_name}: {exc}")


@app.on_event("startup")
def startup_event():
    load_models()


@app.get("/")
async def home():
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "loaded_models": list(models.keys()),
        "model_errors": model_load_errors,
    }


@app.get("/models")
async def available_models():
    return {
        "available_models": [
            {"id": key, "name": "Custom CNN" if key == "custom_cnn" else "MobileNetV2"}
            for key in models
        ],
        "errors": model_load_errors,
    }


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    model_name: str = Query(default="custom_cnn", pattern="^(custom_cnn|mobilenetv2)$"),
):
    if model_name not in models:
        detail = model_load_errors.get(model_name, "Selected model is not loaded.")
        raise HTTPException(status_code=503, detail=detail)

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="Please upload an image file.")

    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(contents) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Image must be smaller than 10 MB.")

    try:
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        # Match the notebook's prediction preprocessing: RGB, 224x224, values / 255.
        image = image.resize(IMAGE_SIZE)
        image_array = np.asarray(image, dtype=np.float32) / 255.0
        image_array = np.expand_dims(image_array, axis=0)
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(status_code=400, detail="The uploaded file is not a valid image.")

    try:
        probabilities = models[model_name].predict(image_array, verbose=0)
        probabilities = np.asarray(probabilities).reshape(-1)

        if probabilities.size != 2:
            raise ValueError(
                f"Expected 2 class probabilities, but model returned {probabilities.size} values."
            )

        predicted_index = int(np.argmax(probabilities))
        confidence = float(probabilities[predicted_index]) * 100.0

        return {
            "filename": file.filename,
            "model": model_name,
            "prediction": CLASS_NAMES[predicted_index],
            "class_index": predicted_index,
            "confidence": round(confidence, 2),
            "probabilities": {
                CLASS_NAMES[0]: round(float(probabilities[0]) * 100.0, 2),
                CLASS_NAMES[1]: round(float(probabilities[1]) * 100.0, 2),
            },
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(exc)}")

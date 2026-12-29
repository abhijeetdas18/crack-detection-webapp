# CrackVision — Crack Detection Web App

This project serves your trained crack-detection models through a FastAPI backend and a browser-based HTML/CSS/JavaScript frontend.

## Project layout

```text
crack_detection_webapp/
├── backend/
│   ├── main.py
│   └── requirements.txt
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
├── models/
│   ├── custom_cnn_crack_detection.keras
│   └── mobilenetv2_crack_detection.keras
└── README.md
```

## 1. Put the model files in the models folder

Copy both `.keras` files into `models/`:
- `custom_cnn_crack_detection.keras`
- `mobilenetv2_crack_detection.keras`

## 2. Create and activate a virtual environment

From the project root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

## 3. Install dependencies

```bash
pip install -r backend/requirements.txt
```

TensorFlow installation can vary by Python version and macOS hardware. If pip reports that no compatible TensorFlow wheel exists, use a Python version supported by the TensorFlow release (Python 3.10 or 3.11 is a sensible starting point) and recreate the virtual environment.

## 4. Start the server

From the project root:

```bash
uvicorn backend.main:app --reload
```

Open:

- Website: http://127.0.0.1:8000
- API docs: http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/health

The first startup loads the models and may take some time. Check the terminal for `[OK] Loaded ...` or a model-loading error.

## Notes

- The notebook's prediction preprocessing is replicated: RGB image, resize to 224×224, convert to float32 and divide by 255.
- Class index 0 is `No Crack`; class index 1 is `Crack`, matching the notebook's prediction function.
- The API does not save uploaded images.
- This is a binary image classifier. Its output is a class prediction and confidence, not a pixel-level crack segmentation or a structural safety assessment.

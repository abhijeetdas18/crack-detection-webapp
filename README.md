# CrackVision — Surface Crack Detection Web App

A web app that classifies surface images as **Crack** or **No Crack** using TensorFlow/Keras models served by FastAPI.
Includes a custom CNN and a MobileNetV2-based model, with a plain HTML, CSS and JavaScript frontend.

## Features

- Image upload and crack classification in the browser
- Model selector: custom CNN or MobileNetV2
- Confidence score and per-class probabilities
- `POST /predict` and `GET /models` API endpoints (10 MB upload limit)
- REST API with interactive Swagger documentation at `/docs`
- Health check endpoint at `/health`
- In-memory processing: uploaded images are not saved to disk

## Dataset & Preprocessing

The full workflow is in [`notebooks/CrackDetection.ipynb`](notebooks/CrackDetection.ipynb).

| Item | Detail |
| --- | --- |
| Source images | 30,000 (15,000 Positive / Crack, 15,000 Negative / No Crack) |
| Resizing | Converted to RGB at 224×224 |
| Deduplication | SHA-256 of resized files: 11,688 exact duplicates removed, 18,312 kept |
| Split | Stratified 80/10/10, `random_state=42` |
| Train / validation / test | 14,649 / 1,831 / 1,832 |
| Scaling | Cast to `float32`, divided by `255.0` |
| Pipeline | `tf.data.Dataset`, batch size 16, `AUTOTUNE` prefetching |

Raw images are excluded from Git.

## Model Comparison

| Model | File in `models/` | Size | Test Accuracy | Precision | Recall | F1-Score |
| --- | --- | --- | --- | --- | --- | --- |
| Custom CNN | `custom_cnn_crack_detection.keras` | 1.3 MB | 97.16% | 98.91% | 97.10% | 98.00% |
| MobileNetV2 (transfer learning) | `mobilenetv2_crack_detection.keras` | 8.8 MB | 99.78% | 99.85% | 99.85% | 99.85% |

Precision, recall and F1 are for the Crack class, on the deduplicated test set (1,312 Crack, 520 No Crack).

## Tech Stack

| Area | Tools |
| --- | --- |
| Language | Python |
| Machine learning | TensorFlow, tf-keras, TensorFlow Hub, NumPy, scikit-learn |
| Imaging and plots | Pillow, OpenCV (Grad-CAM in notebook), Matplotlib, Seaborn |
| Backend | FastAPI, Uvicorn |
| Frontend | HTML5, CSS3, Vanilla JavaScript |

## Project Layout

```text
crack-detection-webapp/
├── backend/
│   ├── main.py                  # FastAPI application
│   └── requirements.txt
├── frontend/
│   ├── index.html
│   ├── script.js
│   └── style.css
├── models/
│   ├── custom_cnn_crack_detection.keras
│   └── mobilenetv2_crack_detection.keras
├── notebooks/
│   └── CrackDetection.ipynb     # Preprocessing, training, evaluation
├── .gitignore
└── README.md
```

## Getting Started

Use Python 3.11 (the version used in the notebook). The first MobileNetV2 load needs internet access to fetch its TensorFlow Hub layer.

### 1. Clone

```bash
git clone https://github.com/abhijeetdas18/crack-detection-webapp.git
cd crack-detection-webapp
```

### 2. Create a virtual environment

```bash
python3.11 -m venv .venv    # Windows: py -3.11 -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows (PowerShell)
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r backend/requirements.txt
```

These are the app's dependencies only. The notebook also needs Matplotlib, Seaborn, scikit-learn, OpenCV and Jupyter.

### 4. Run

```bash
uvicorn backend.main:app --reload
```

| Page | URL |
| --- | --- |
| Web app | http://127.0.0.1:8000/ |
| Swagger docs | http://127.0.0.1:8000/docs |
| Health check | http://127.0.0.1:8000/health |

## Notes & Limitations

- Binary classification only: the app does not locate, segment or measure cracks.
- The test set comes from the same dataset as training, so the scores do not show performance on new sites or cameras.
- Deduplication removes exact matches only; near-duplicates may remain across splits.
- Performance on images unlike the training data (different materials, lighting, distance or clutter) may be lower.
- This is not a substitute for professional structural inspection.
- Uploaded images are processed in memory and not saved to disk.
- The training images are not included, so re-running the notebook requires a local copy of the dataset.

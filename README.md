# CrackVision — Surface Crack Detection Web App

A web app that classifies surface images as **Crack** or **No Crack** using TensorFlow/Keras models served by FastAPI.
Includes a custom CNN and a MobileNetV2-based model, with a plain HTML, CSS and JavaScript frontend.

## Features

- Image upload and crack classification in the browser
- Two saved models: a custom CNN and MobileNetV2
- REST API with interactive Swagger documentation at `/docs`
- Health check endpoint at `/health`
- In-memory processing: uploaded images are not saved to disk

## Dataset & Preprocessing

The full workflow is in [`notebooks/CrackDetection.ipynb`](notebooks/CrackDetection.ipynb).

| Item | Detail |
| --- | --- |
| Images | 30,000 RGB |
| Classes | 15,000 Positive (Crack), 15,000 Negative (No Crack) |
| Split | Stratified 80/20, `random_state=42` (24,000 train, 6,000 test) |
| Input size | 224×224 |
| Scaling | Cast to `float32`, divided by `255.0` |
| Pipeline | `tf.data.Dataset`, batch size 16, `AUTOTUNE` prefetching |

Raw images are excluded from Git.

## Model Comparison

| Model | File in `models/` | Size | Test Accuracy | Precision | Recall | F1-Score |
| --- | --- | --- | --- | --- | --- | --- |
| Custom CNN | `custom_cnn_crack_detection.keras` | 1.3 MB | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| MobileNetV2 | `mobilenetv2_crack_detection.keras` | 8.8 MB | _TBD_ | _TBD_ | _TBD_ | _TBD_ |

## Tech Stack

| Area | Tools |
| --- | --- |
| Language | Python |
| Machine learning | TensorFlow/Keras, NumPy, scikit-learn |
| Imaging and plots | Pillow, Matplotlib, Seaborn |
| Backend | FastAPI, Uvicorn |
| Frontend | HTML5, CSS3, Vanilla JavaScript |

## Project Layout

```text
crack-detection-webapp/
├── backend/
│   ├── main.py                  # FastAPI application
│   └── requirements.txt
├── frontend/                    # HTML, CSS, JavaScript
├── models/
│   ├── custom_cnn_crack_detection.keras
│   └── mobilenetv2_crack_detection.keras
├── notebooks/
│   └── CrackDetection.ipynb     # Preprocessing, training, evaluation
├── .gitignore
└── README.md
```

## Getting Started

### 1. Clone

```bash
git clone https://github.com/abhijeetdas18/crack-detection-webapp.git
cd crack-detection-webapp
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv    # Windows: python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows (PowerShell)
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r backend/requirements.txt
```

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
- Performance on images unlike the training data (different materials, lighting, distance or clutter) may be lower.
- This is not a substitute for professional structural inspection.
- Uploaded images are processed in memory and not saved to disk.
- The training images are not included, so re-running the notebook requires a local copy of the dataset.

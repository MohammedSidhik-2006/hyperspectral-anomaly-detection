# Hyperspectral Anomaly Detection Platform

**Unsupervised hyperspectral image analysis for agricultural field monitoring, spectral anomaly detection, and interactive region exploration.**

Built with **FastAPI**, **Streamlit**, **NumPy/SciPy**, **scikit-learn**, **OpenCV**, and **Matplotlib**, this platform detects spectrally unusual zones without requiring labeled training data and translates mathematical anomaly scores into clear maps, prioritized region summaries, and spectral comparisons for both field practitioners and researchers.

---

## Table of Contents

- [Key Capabilities](#key-capabilities)
- [Architecture & Data Flow](#architecture--data-flow)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Environment Configuration](#environment-configuration)
- [Using the Dashboard](#using-the-dashboard)
- [API Reference](#api-reference)
- [Dataset Support & Detection Behavior](#dataset-support--detection-behavior)
- [Testing](#testing)

---

## Key Capabilities

### Detection & Spatial Analysis
- **RX (Reed–Xiaoli) Anomaly Detection:** Computes pixel-wise squared Mahalanobis distance (`np.linalg.pinv` covariance inverse in `float64`) from the global scene background spectrum.
- **Spatial Refinement:** Applies a `3×3` OpenCV morphological opening and closing pass to filter isolated pixel noise before connected-component extraction (`min_area = 5` pixels).
- **Priority Ranking & Context:** Ranks candidate zones by peak anomaly intensity (`#1` = strongest), classifies priority (`High`, `Moderate`, `Low`) relative to the scene median baseline, identifies field quadrant (`North-East`, `Center`, etc.), and highlights the most divergent spectral band.
- **Crisp, Collision-Free Map Overlays:** Upscales false-color overlays with nearest-neighbor pixel fidelity, severity-colored bounding boxes, and collision-avoiding `#id` badges.
- **K-Means Field Segmentation:** Unsupervised clustering (`k <= 4`, adapting safely to scenes with fewer distinct spectra) to map dominant crop/soil surface zones.

### Interactive Dashboard
- **Sample & Custom `.mat` Workflows:** One-click analysis of the included Indian Pines scene or custom `.mat` upload with automatic multi-variable detection (`/inspect-upload`).
- **Interactive Candidate Regions Explorer:** Filter by priority (`All`, `High`, `Moderate`, `Low`), switch between **All Highlighted Zones** and **Focus & Zoom Selected Zone**, inspect inline spectral profiles, and review a full sortable summary table.
- **Spectral Signature Deep-Dive:** Dual-panel comparison of each zone against the field baseline alongside a `Zone − Field Average` difference plot highlighting the top 3 divergent bands.

---

## Architecture & Data Flow

```text
User Browser
    │  HTTP / WebSocket
    ▼
Streamlit Frontend (src/frontend/app.py, Port 8501)
    │  Persistent requests.Session -> BACKEND_URL (default: http://127.0.0.1:8000)
    ▼
FastAPI Backend (src/backend/app.py, Port 8000)
    ├── Non-blocking worker execution via run_in_threadpool
    ├── .mat Loading & Cube Validation (scipy.io.loadmat, float64 normalization)
    ├── RX / K-Means Modeling & Thread-Safe Matplotlib PNG Rendering
    └── Spatial Analysis (src/backend/spatial_analysis.py via OpenCV)
```

---

## Project Structure

```text
hyperspectral-anomaly-detection/
├── README.md                              # Project documentation
├── requirements.txt                       # Pinned Python dependencies
├── .env.example                           # Optional environment variable template
├── .gitignore                             # Git ignore rules
├── start_app.py                           # Full-stack launcher (FastAPI + Streamlit)
├── run.py                                 # Backend-only development launcher
├── src/
│   ├── __init__.py
│   ├── backend/
│   │   ├── __init__.py
│   │   ├── app.py                         # FastAPI routes, MAT loading, RX/K-Means, PNG encoding
│   │   └── spatial_analysis.py            # Morphological cleaning, region extraction, overlays
│   └── frontend/
│       ├── __init__.py
│       └── app.py                         # Streamlit multi-tab interactive dashboard
├── data/
│   ├── Pine_Dataset/
│   │   └── Pines_Dataset.mat              # Included Indian Pines demo cube (145×145×200, uint16)
│   └── user_uploads/
│       └── .gitkeep                       # Temporary staging folder (cleaned after each request)
├── notebooks/
│   └── algorithms_and_evaluation.ipynb    # Experimental AnomalyDetectionSuite (RX, K-Means, PCA, IForest)
├── test_api.py                            # Core API & threshold tests (4 tests)
├── test_upload.py                         # Upload validation & algorithm tests (5 tests)
├── test_errors.py                         # Error handling & schema tests (8 tests)
└── test_frontend_backend.py               # End-to-end backend integration tests (7 tests)
```

---

## Getting Started

### Prerequisites
- Python 3.8 or higher
- `pip`

### Installation

```bash
git clone https://github.com/MohammedSidhik-2006/hyperspectral-anomaly-detection.git
cd hyperspectral-anomaly-detection

# Create and activate a virtual environment
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# Install pinned dependencies
pip install -r requirements.txt
```

### Running the Application

**Option 1 — Launch Both Backend & Frontend Together (Recommended):**
```bash
python start_app.py
```

**Option 2 — Run Services Separately:**

Terminal 1 (Backend):
```bash
python run.py
# Or: python -m uvicorn src.backend.app:app --host 0.0.0.0 --port 8000
```

Terminal 2 (Frontend):
```bash
streamlit run src/frontend/app.py --server.port 8501
```

### URLs
- **Dashboard:** http://localhost:8501
- **Backend Health Check:** http://127.0.0.1:8000/
- **OpenAPI / Swagger Docs:** http://127.0.0.1:8000/docs

---

## Environment Configuration

Optional environment variables are documented in [`.env.example`](.env.example). Set them in your shell (or configure VS Code's `python.envFile` to point to `.env`) before launching:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `BACKEND_URL` | `http://127.0.0.1:8000` | Backend base URL used by `src/frontend/app.py`. Using `127.0.0.1` avoids Windows `localhost` IPv6 lookup delays. |
| `CORS_ORIGINS` | `*` | Comma-separated allowed browser origins for FastAPI CORS (e.g. `http://localhost:8501,http://127.0.0.1:8501`). When `*` is used, `allow_credentials` is disabled automatically to comply with the CORS specification. |

---

## Using the Dashboard

1. **Choose a Dataset:** Click **Analyze Indian Pines** for the built-in scene, or upload a custom `.mat` file. If a `.mat` file contains multiple 3D cubes, select the desired variable from the dropdown detected automatically via `/inspect-upload`.
2. **Overview:** Review scene dimensions, band count, signal range, summary banner, and the false-color composite preview.
3. **Anomaly Map:** Adjust **Detection Sensitivity (%)** (`1%–20%`) to compare the continuous RX score heatmap, initial percentile mask, and morphologically cleaned anomaly mask.
4. **Candidate Regions:** Filter regions by priority (`All`, `High`, `Moderate`, `Low`), toggle between **All Highlighted Zones** and **Focus & Zoom Selected Zone**, inspect the plain-language assessment + inline spectral plot, and browse the complete zones table.
5. **Spectral Analysis:** Compare a zone's mean spectrum against the field baseline alongside the `Zone − Field Average` difference plot and top 3 divergent spectral bands.
6. **Field Zones:** Run K-Means segmentation to partition the entire scene into up to 4 spectral surface clusters.

---

## API Reference

### `GET /`
Health check returning `{"message": "Hyperspectral Anomaly Detection Backend API", "status": "running"}`.

### `POST /inspect-upload`
Inspects an uploaded `.mat` file and lists all valid real-valued 3D numeric arrays (`H > 1, W > 1, B > 1`).
```bash
curl -X POST http://127.0.0.1:8000/inspect-upload -F "file=@dataset.mat"
```

### `POST /analyze-demo`
Runs analysis on `data/Pine_Dataset/Pines_Dataset.mat` (`indian_pines_corrected`).
- **Query parameters:** `algorithm` (`"rx"` or `"kmeans"`, default `"rx"`), `threshold` (`1–99`, default `5`).
```bash
curl -X POST "http://127.0.0.1:8000/analyze-demo?algorithm=rx&threshold=5"
```

### `POST /analyze-upload`
Uploads and analyzes a custom `.mat` cube.
- **Form field:** `file` (`.mat` file)
- **Query parameters:** `algorithm` (`"rx"` or `"kmeans"`), `threshold` (`1–99`), `variable_name` (optional cube variable name)
```bash
curl -X POST "http://127.0.0.1:8000/analyze-upload?algorithm=rx&threshold=5&variable_name=my_cube" \
  -F "file=@dataset.mat"
```

### `POST /upload-image/`
Legacy alias for `/analyze-upload` (defaults to `algorithm="kmeans"`, `threshold=5`).

---

## Dataset Support & Detection Behavior

- **Accepted files:** MATLAB v5/v7 `.mat` files containing at least one real numeric 3D cube `(Height × Width × Bands)` with every dimension `>= 2`.
- **Rejected files:** MATLAB v7.3 (HDF5) files (not supported by `scipy.io.loadmat`), non-`.mat` files, standard RGB images (`.png`, `.jpg`, `.jpeg`, `.tiff`, `.tif`, `.bmp`, `.gif`), corrupted `.mat` files, and 2D/non-numeric arrays (all return HTTP `400` with a descriptive error).
- **Spatial filtering tradeoff:** The `3×3` morphological opening + `min_area = 5` filter prevents random background noise from creating false-positive regions on uniform scenes, while accurately isolating contiguous anomalies of `3×3` pixels or larger.

---

## Testing

Ensure the backend server is running on port `8000` (e.g., via `python run.py` or `python start_app.py`), then run the integration suites:

```bash
python test_api.py
python test_upload.py
python test_errors.py
python test_frontend_backend.py
```

Expected total across the four suites: **24/24 tests passing**.

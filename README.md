# Hyperspectral Anomaly Detection

A full-stack hyperspectral anomaly detection application with FastAPI backend and Streamlit frontend.

## Features

- **Multiple Detection Algorithms**:
  - K-Means clustering for anomaly segmentation
  - RX (Reed-Xiaoli) detector with adjustable threshold
  
- **File Support**:
  - Hyperspectral `.mat` files
  - Regular images (PNG, JPG, JPEG, TIFF)
  
- **Visualization**:
  - False color composite generation
  - Anomaly maps with color coding
  - Overlay visualization for regular images

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Start the application
python start_app.py

# 3. Open browser to http://localhost:8501
```

That's it! The application is now running.

## Alternative Startup Methods

### Option A: Run Both Services Together (Recommended)
```bash
python start_app.py
```
Starts both backend (port 8000) and frontend (port 8501)

### Option B: Run Services Separately

**Terminal 1 - Backend:**
```bash
python run.py
# or on Windows
start_backend.bat
```

**Terminal 2 - Frontend:**
```bash
streamlit run src/frontend/app.py
# or on Windows
start_frontend.bat
```

### Option C: Test Connection
```bash
python test_connection.py
```
Verifies both services are running correctly

## Usage

1. Open the frontend at http://localhost:8501
2. Upload a hyperspectral `.mat` file or regular image
3. Select detection algorithm:
   - **K-Means**: Segments image into 4 groups (best for distinct materials)
   - **RX Detector**: Finds statistical outliers (best for rare anomalies)
4. For RX, adjust the threshold slider (1-20%):
   - Lower (1-5%): Only strongest anomalies
   - Higher (10-20%): More sensitive detection
5. Click "🚀 Start Detection"
6. View and download results:
   - **False Color Composite**: Enhanced spectral visualization
   - **Anomaly Heat Map** (RX): Red/bright = anomalies, dark = normal
   - **Segmentation Map** (K-Means): Each color = one cluster/group
   - **Overlay**: Anomalies shown on original image

## Understanding the Results

### 🎨 False Color Composite
- Combines different spectral bands into RGB visualization
- Shows material properties not visible to human eye
- Different colors represent different spectral signatures

### 🔥 Anomaly Heat Map (RX Algorithm)
- **Red/Bright areas**: High anomaly (unusual pixels)
- **Dark areas**: Normal background
- Best for: Defect detection, finding rare objects, quality control

### 🎯 Segmentation Map (K-Means Algorithm)
- **Each color**: One of 4 clusters
- **Same color**: Similar spectral properties
- Best for: Material classification, scene segmentation

### 🔀 Overlay Visualization
- Original image blended with detection results
- Shows exact location of anomalies/clusters in context

## Project Structure

```
hyperspectral-anomaly-detection/
├── src/
│   ├── backend/
│   │   └── app.py          # FastAPI backend
│   └── frontend/
│       └── app.py          # Streamlit frontend
├── data/
│   ├── cave/               # Sample hyperspectral datasets
│   └── user_uploads/       # Uploaded files storage
├── notebooks/              # Jupyter notebooks for experiments
├── requirements.txt        # Python dependencies
├── start_app.py           # Full stack launcher
├── run.py                 # Backend only launcher
└── README.md              # This file
```

## API Endpoints

### POST /upload-image/

Upload and process an image or hyperspectral file.

**Parameters:**
- `file`: Image or .mat file (multipart/form-data)
- `algorithm`: "kmeans" or "rx" (query parameter)
- `threshold`: 1-20 for RX algorithm (query parameter)

**Response:**
```json
{
  "filename": "example.mat",
  "false_color_image": "base64_encoded_image",
  "anomaly_map_image": "base64_encoded_image",
  "algorithm": "rx",
  "threshold": 5,
  "shape": [256, 256]
}
```

### GET /

Health check endpoint.

## Technologies

- **Backend**: FastAPI, NumPy, scikit-learn, scikit-image, SciPy
- **Frontend**: Streamlit, Pillow, Requests
- **Algorithms**: K-Means clustering, RX (Reed-Xiaoli) detector

## Notes

- The backend automatically converts regular images to pseudo-hyperspectral cubes
- Hyperspectral `.mat` files are resized to 256x256 for processing
- CORS is enabled for cross-origin requests
- All uploaded files are stored in `data/user_uploads/`

---

**Project by Batch-11 [2025]**

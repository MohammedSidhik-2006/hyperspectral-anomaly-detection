from fastapi import FastAPI, File, UploadFile, Query
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import numpy as np
import shutil, os, io, base64, scipy.io
from sklearn.cluster import KMeans
from skimage.transform import resize
import matplotlib.pyplot as plt

app = FastAPI()

# Enable CORS for frontend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "data/user_uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Convert RGB image to pseudo hyperspectral cube by repeating RGB bands
def rgb_to_cube(img: Image.Image, bands=31):
    img_arr = np.array(img.convert("RGB")).astype(float) / 255.0
    h, w, _ = img_arr.shape
    cube = np.zeros((h, w, bands))
    for i in range(bands):
        cube[:, :, i] = img_arr[:, :, i % 3]
    return cube

# Load and preprocess .mat hyperspectral cube
def preprocess_mat(file_path):
    mat = scipy.io.loadmat(file_path)
    for key in ['img_cube', 'cube', 'reflectance', 'indian_pines_corrected']:
        if key in mat:
            hsi_cube = mat[key]
            break
    else:
        raise ValueError("No hyperspectral cube found")
    bands = hsi_cube.shape[2]
    resized = np.zeros((256, 256, bands))
    for i in range(bands):
        resized[:, :, i] = resize(hsi_cube[:, :, i], (256, 256), anti_aliasing=True)
    norm_cube = (resized - resized.min(axis=(0, 1))[None, None, :]) / \
                (resized.max(axis=(0, 1))[None, None, :] - resized.min(axis=(0, 1))[None, None, :] + 1e-8)
    return norm_cube

# K-Means based anomaly detection
def kmeans_detect(cube):
    h, w, b = cube.shape
    flat = cube.reshape(-1, b)
    kmeans = KMeans(n_clusters=4, random_state=42)
    labels = kmeans.fit_predict(flat)
    return labels.reshape(h, w)

# RX anomaly detection
def rx_detector(cube, threshold_percent=5):
    h, w, b = cube.shape
    flat = cube.reshape(-1, b)
    mean_vec = flat.mean(axis=0)
    cov = np.cov(flat, rowvar=False)
    cov_inv = np.linalg.pinv(cov)
    diff = flat - mean_vec
    rx_scores = np.sum(diff @ cov_inv * diff, axis=1)
    rx_map = rx_scores.reshape(h, w)
    
    # Apply threshold to highlight top anomalies
    threshold_value = np.percentile(rx_map, 100 - threshold_percent)
    rx_map_thresholded = np.where(rx_map >= threshold_value, rx_map, 0)
    
    # Normalize
    rx_map_thresholded = (rx_map_thresholded - rx_map_thresholded.min()) / (rx_map_thresholded.max() - rx_map_thresholded.min() + 1e-8)
    return rx_map_thresholded

def create_false_color(cube):
    bands = cube.shape[2]
    bands_idx = [10, bands//2, bands-1] if bands > 20 else [0,1,2]
    fc = np.stack([cube[:,:,i] for i in bands_idx], axis=-1)
    fc = (fc - fc.min()) / (fc.max() - fc.min() + 1e-8)
    return fc

def encode_img(img, cmap=None):
    fig, ax = plt.subplots(figsize=(5,5))
    if cmap:
        ax.imshow(img, cmap=cmap)
    else:
        ax.imshow(img)
    ax.axis('off')
    buf=io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode()

@app.post("/upload-image/")
async def upload_image(
    file: UploadFile = File(...), 
    algorithm: str = Query("kmeans"),
    threshold: int = Query(5)
):
    save_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(save_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    ext = file.filename.split(".")[-1].lower()
    if ext == 'mat':
        cube = preprocess_mat(save_path)
    elif ext in ['png','jpg','jpeg','tiff']:
        img = Image.open(save_path)
        cube = rgb_to_cube(img)
    else:
        return JSONResponse({"error": "Unsupported file type"}, status_code=400)

    false_color = create_false_color(cube)
    false_color_b64 = encode_img(false_color)

    if algorithm == "kmeans":
        anomaly_map = kmeans_detect(cube)
        anomaly_b64 = encode_img(anomaly_map, cmap='tab10')
    elif algorithm == "rx":
        anomaly_map = rx_detector(cube, threshold_percent=threshold)
        anomaly_b64 = encode_img(anomaly_map, cmap='hot')
    else:
        return JSONResponse({"error": "Invalid algorithm selected"}, status_code=400)

    return JSONResponse({
        "filename": file.filename,
        "false_color_image": false_color_b64,
        "anomaly_map_image": anomaly_b64,
        "algorithm": algorithm,
        "threshold": threshold,
        "shape": list(anomaly_map.shape)
    })

@app.get("/")
async def root():
    return {"message": "Hyperspectral Anomaly Detection Backend API", "status": "running"}

from fastapi import FastAPI, File, UploadFile, Query
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import shutil
import os
import io
import uuid
import base64
import scipy.io
from sklearn.cluster import KMeans
import matplotlib  # noqa: E402
matplotlib.use('Agg')
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402

# Import spatial analysis functions
from src.backend.spatial_analysis import (
    clean_anomaly_mask,
    extract_candidate_regions,
    extract_region_spectral_signature,
    generate_bounding_box_overlay,
    generate_display_overlay,
)

app = FastAPI()

# Enable CORS cleanly (never pair wildcard '*' with allow_credentials=True)
_raw_origins = os.getenv("CORS_ORIGINS", "*").strip()
_cors_origins = [o.strip() for o in _raw_origins.split(",") if o.strip()] if _raw_origins else ["*"]
_allow_credentials = "*" not in _cors_origins

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=_allow_credentials,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

UPLOAD_DIR = "data/user_uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Path to the actual Indian Pines dataset
DEMO_DATASET_PATH = "data/Pine_Dataset/Pines_Dataset.mat"


def _is_valid_cube_array(arr):
    """Return True if arr is a real-valued numeric 3D array with all dims > 1."""
    if not isinstance(arr, np.ndarray) or arr.ndim != 3:
        return False
    if not np.issubdtype(arr.dtype, np.number) or np.issubdtype(arr.dtype, np.complexfloating):
        return False
    h, w, b = arr.shape
    return h > 1 and w > 1 and b > 1


def _load_mat_file(file_path):
    """Load a .mat file with clear ValueError messages for invalid/unsupported files."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(file_path)
    try:
        return scipy.io.loadmat(file_path)
    except NotImplementedError as e:
        raise ValueError(
            "MATLAB v7.3 (HDF5) .mat files are supported only in v5/v7 format; please re-save as MATLAB v5/v7 (.mat)."
        ) from e
    except Exception as e:
        raise ValueError(f"Invalid or corrupted .mat file: {str(e)}") from e


def _sanitize_upload_filename(filename):
    """Extract a safe basename from an uploaded filename."""
    if not filename:
        return ""
    safe_name = os.path.basename(filename).strip()
    if safe_name in {"", ".", ".."}:
        return ""
    return safe_name


def detect_hyperspectral_candidates(mat_dict):
    """
    Analyzes all variables in a MAT file and identifies potential hyperspectral cubes.
    Filters out MATLAB metadata variables.
    
    Returns:
      - List of candidate dictionaries with (name, shape, dtype, size_mb)
    """
    metadata_vars = {'header', 'version', 'globals', '__header__', '__version__', '__globals__'}
    candidates = []
    
    for var_name, var_value in mat_dict.items():
        # Skip metadata variables
        if var_name in metadata_vars or var_name.startswith('__'):
            continue
        
        if _is_valid_cube_array(var_value):
            candidates.append({
                'name': var_name,
                'shape': list(var_value.shape),
                'dtype': str(var_value.dtype),
                'size_mb': round(float(var_value.nbytes) / (1024 * 1024), 4)
            })
    
    return candidates


def load_and_validate_hyperspectral_cube(file_path, variable_name=None):
    """
    Loads a .mat file and extracts the hyperspectral cube.
    
    Args:
      - file_path: path to .mat file
      - variable_name: specific variable to load (if None, auto-detect)
    
    Returns:
      - tuple: (hsi_cube, variable_name)
    
    Raises:
      - ValueError if no valid cube found or invalid structure
    """
    mat = _load_mat_file(file_path)
    
    # If variable name specified, use it
    if variable_name:
        if variable_name not in mat:
            raise ValueError(f"Variable '{variable_name}' not found in MAT file")
        hsi_cube = mat[variable_name]
    else:
        # Auto-detect: check common names first
        for key in ["indian_pines_corrected", "img_cube", "cube", "reflectance", 
                   "scene", "data", "array", "image", "hyperspectral"]:
            if key in mat and _is_valid_cube_array(mat[key]):
                hsi_cube = mat[key]
                variable_name = key
                break
        
        # If not found, search all 3D numeric arrays
        if variable_name is None:
            candidates = detect_hyperspectral_candidates(mat)
            if len(candidates) == 0:
                raise ValueError("No valid hyperspectral cubes found in MAT file")
            elif len(candidates) == 1:
                # Auto-select the only candidate
                variable_name = candidates[0]['name']
                hsi_cube = mat[variable_name]
            else:
                # Multiple candidates - return info for user selection
                raise ValueError(f"Multiple potential cubes detected. Please specify which to analyze. Options: {[c['name'] for c in candidates]}")
    
    # Validate it's a real-valued 3D numeric array
    if not isinstance(hsi_cube, np.ndarray):
        raise ValueError("Selected variable is not a numeric array")
    
    if not np.issubdtype(hsi_cube.dtype, np.number) or np.issubdtype(hsi_cube.dtype, np.complexfloating):
        raise ValueError(f"Selected variable has unsupported dtype '{hsi_cube.dtype}'; expected real numeric data")
    
    if len(hsi_cube.shape) != 3:
        raise ValueError(f"Selected variable has {len(hsi_cube.shape)} dimensions; expected 3D hyperspectral cube")
    
    # Validate dimensions are reasonable (not tiny)
    h, w, b = hsi_cube.shape
    if h < 2 or w < 2 or b < 2:
        raise ValueError(f"Invalid dimensions {hsi_cube.shape}; all dimensions must be > 1")
    
    return hsi_cube, variable_name


def preprocess_cube(hsi_cube):
    """
    Normalizes the hyperspectral cube to [0, 1].
    Spatial interpolation is explicitly avoided to preserve spectral signatures.
    """
    try:
        h, w, bands = hsi_cube.shape
        dtype_str = str(hsi_cube.dtype)
        
        # Convert to float64 before arithmetic to prevent signed-integer overflow
        cube_float = np.asarray(hsi_cube, dtype=np.float64)
        hsi_cube_clean = np.nan_to_num(cube_float, nan=0.0, posinf=0.0, neginf=0.0)
        
        min_val = float(np.min(hsi_cube_clean))
        max_val = float(np.max(hsi_cube_clean))

        metadata = {
            "height": h,
            "width": w,
            "bands": bands,
            "dtype": dtype_str,
            "min": min_val,
            "max": max_val,
        }

        # Min-max normalization per band to [0,1], safely handling constant bands
        cube_min = hsi_cube_clean.min(axis=(0, 1), keepdims=True)
        cube_max = hsi_cube_clean.max(axis=(0, 1), keepdims=True)
        band_range = cube_max - cube_min
        
        safe_denom = np.where(band_range > 1e-12, band_range, 1.0)
        norm_cube = np.where(band_range > 1e-12, (hsi_cube_clean - cube_min) / safe_denom, 0.0)
        norm_cube = np.clip(norm_cube, 0.0, 1.0)

        return norm_cube, metadata
    except Exception as e:
        print(f"Error in preprocess_cube: {e}")
        raise ValueError(f"Failed to preprocess hyperspectral cube: {str(e)}")


def kmeans_detect(cube):
    """Applies K-Means clustering to group similar spectral pixels."""
    try:
        h, w, b = cube.shape
        flat = np.asarray(cube, dtype=np.float64).reshape(-1, b)
        flat = np.nan_to_num(flat, nan=0.0, posinf=0.0, neginf=0.0)
        n_unique = len(np.unique(np.round(flat, 8), axis=0))
        n_clusters = min(4, max(1, n_unique))
        if n_clusters == 1:
            return np.zeros((h, w), dtype=np.int32)
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = kmeans.fit_predict(flat)
        return labels.reshape(h, w)
    except Exception as e:
        print(f"Error in K-Means detection: {e}")
        return np.zeros((h, w), dtype=np.int32)


def rx_anomaly_detection(cube):
    """
    Computes the RX anomaly score for each pixel.
    Calculates the Mahalanobis distance from the scene background mean.
    """
    try:
        h, w, b = cube.shape
        flat = np.asarray(cube, dtype=np.float64).reshape(-1, b)
        if flat.shape[0] < 2:
            return np.zeros((h, w), dtype=np.float64)

        mean_vec = flat.mean(axis=0)
        cov = np.cov(flat, rowvar=False)
        if np.allclose(cov, 0.0):
            return np.zeros((h, w), dtype=np.float64)
        
        # Handle singular covariance matrices
        cov_inv = np.linalg.pinv(cov)
        diff = flat - mean_vec

        # Squared Mahalanobis distance with non-negativity & NaN/inf protection
        rx_scores = np.sum((diff @ cov_inv) * diff, axis=1)
        rx_scores = np.nan_to_num(rx_scores, nan=0.0, posinf=0.0, neginf=0.0)
        rx_scores = np.maximum(rx_scores, 0.0)
        return rx_scores.reshape(h, w)
    except Exception as e:
        print(f"Error in RX anomaly detection: {e}")
        # Return zero scores as fallback
        return np.zeros((h, w), dtype=np.float64)


def threshold_anomaly_scores(rx_scores, threshold_percent=5):
    """Thresholds the continuous RX score map into a binary candidate mask."""
    try:
        # Ensure threshold_percent is valid
        threshold_percent = max(1, min(99, int(threshold_percent)))
        if rx_scores.size == 0 or float(np.max(rx_scores)) <= float(np.min(rx_scores)):
            return np.zeros_like(rx_scores, dtype=np.uint8)
        threshold_value = np.percentile(rx_scores, 100 - threshold_percent)
        binary_mask = (rx_scores >= threshold_value).astype(np.uint8)
        return binary_mask
    except Exception as e:
        print(f"Error in threshold_anomaly_scores: {e}")
        # Return empty mask as fallback
        return np.zeros_like(rx_scores, dtype=np.uint8)


def create_false_color_image(cube):
    """Extracts 3 representative bands to create a visible false-color composite."""
    try:
        bands = cube.shape[2]
        # Safely select band indices
        if bands > 20:
            bands_idx = [
                min(10, bands - 1),
                min(bands // 2, bands - 1),
                bands - 1
            ]
        else:
            # For datasets with fewer bands, wrap around
            bands_idx = [
                min(0, bands - 1),
                min(1, bands - 1) if bands > 1 else 0,
                min(2, bands - 1) if bands > 2 else 0
            ]
        
        fc = np.stack([cube[:, :, i] for i in bands_idx], axis=-1)
        fc_min = fc.min()
        fc_max = fc.max()
        
        # Avoid division by zero
        if fc_max > fc_min:
            fc = (fc - fc_min) / (fc_max - fc_min)
        else:
            fc = np.zeros_like(fc)
        
        return fc
    except Exception as e:
        print(f"Error in create_false_color_image: {e}")
        # Return a grayscale version as fallback
        return np.stack([cube[:, :, 0], cube[:, :, 0], cube[:, :, 0]], axis=-1)


def encode_img(img, cmap=None, vmin=None, vmax=None):
    """Renders a numpy array as a base64 encoded PNG using thread-safe Matplotlib Figure."""
    try:
        arr = np.asarray(img)
        if cmap is None and np.issubdtype(arr.dtype, np.floating):
            arr = np.clip(arr, 0.0, 1.0)

        fig = Figure(figsize=(5, 5))
        FigureCanvasAgg(fig)
        ax = fig.add_subplot(111)
        if cmap:
            ax.imshow(arr, cmap=cmap, interpolation="nearest", vmin=vmin, vmax=vmax)
        else:
            ax.imshow(arr, interpolation="nearest")
        ax.axis("off")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
        fig.clear()
        buf.seek(0)
        return base64.b64encode(buf.read()).decode()
    except Exception as e:
        print(f"Error encoding image: {e}")
        # Return a simple placeholder encoded image
        fig = Figure(figsize=(1, 1))
        FigureCanvasAgg(fig)
        ax = fig.add_subplot(111)
        ax.imshow([[1]])
        ax.axis("off")
        buf = io.BytesIO()
        fig.savefig(buf, format="png")
        fig.clear()
        buf.seek(0)
        return base64.b64encode(buf.read()).decode()


def process_pipeline(file_path, filename, algorithm, threshold, variable_name=None):
    """Shared pipeline logic for both uploaded files and the demo dataset."""
    try:
        # Validate inputs
        if not isinstance(threshold, int):
            threshold = int(threshold)
        threshold = max(1, min(99, threshold))
        
        if algorithm not in ["rx", "kmeans"]:
            return {"error": "Invalid algorithm. Use 'rx' or 'kmeans'", "status_code": 400}
        
        # Load and validate cube (now supports variable_name parameter)
        raw_cube, selected_var = load_and_validate_hyperspectral_cube(file_path, variable_name)
        cube, metadata = preprocess_cube(raw_cube)
        
    except ValueError as e:
        return {"error": str(e), "status_code": 400}
    except FileNotFoundError as e:
        return {"error": f"File not found: {str(e)}", "status_code": 404}
    except Exception as e:
        return {"error": f"Failed to load dataset: {str(e)}", "status_code": 500}

    try:
        false_color = create_false_color_image(cube)
    except Exception as e:
        return {"error": f"Failed to create false-color image: {str(e)}", "status_code": 500}

    # Construct base response - now includes variable_name
    result = {
        "filename": filename,
        "variable_name": selected_var,
        "metadata": metadata,
        "false_color_image": encode_img(false_color),
        "algorithm": algorithm,
        "threshold": threshold,
    }

    try:
        if algorithm == "kmeans":
            cluster_map = kmeans_detect(cube)
            result["n_clusters"] = int(len(np.unique(cluster_map)))
            result["cluster_map_image"] = encode_img(cluster_map, cmap="tab10", vmin=0, vmax=9)

        elif algorithm == "rx":
            # 1. Detection
            rx_scores = rx_anomaly_detection(cube)
            binary_mask = threshold_anomaly_scores(rx_scores, threshold)

            # 2. Spatial Refinement
            refined_mask = clean_anomaly_mask(binary_mask)
            regions = extract_candidate_regions(refined_mask, rx_scores, min_area=5)

            # 3. Spectral Extraction
            for r in regions:
                try:
                    sigs = extract_region_spectral_signature(cube, r["mask_coords"])
                    r["spectral_signature"] = sigs["region_signature"]
                    r["background_signature"] = sigs["background_signature"]

                    reg_arr = np.asarray(r["spectral_signature"], dtype=np.float64)
                    bg_arr = np.asarray(r["background_signature"], dtype=np.float64)
                    if reg_arr.size > 0 and reg_arr.size == bg_arr.size:
                        diff_arr = reg_arr - bg_arr
                        peak_band = int(np.argmax(np.abs(diff_arr)))
                        r["peak_diff_band"] = peak_band
                        r["diff_direction"] = "higher" if diff_arr[peak_band] >= 0 else "lower"
                    else:
                        r["peak_diff_band"] = 0
                        r["diff_direction"] = "higher"
                except Exception as e:
                    print(f"Error extracting signature for region {r['id']}: {e}")
                    # Use fallback empty signatures
                    r["spectral_signature"] = [0.0] * metadata["bands"]
                    r["background_signature"] = [0.0] * metadata["bands"]
                    r["peak_diff_band"] = 0
                    r["diff_direction"] = "higher"
                finally:
                    # Always remove mask_coords to reduce payload
                    r.pop("mask_coords", None)

            overlay = generate_display_overlay(false_color, regions)

            # 4. Packaging
            result["baseline_rx_median"] = float(np.median(rx_scores)) if rx_scores.size > 0 else 0.0
            result["rx_scores_image"] = encode_img(rx_scores, cmap="hot")
            result["anomaly_mask_image"] = encode_img(binary_mask, cmap="gray", vmin=0, vmax=1)
            result["refined_mask_image"] = encode_img(refined_mask, cmap="gray", vmin=0, vmax=1)
            result["overlay_image"] = encode_img(overlay)
            result["regions"] = regions
    except Exception as e:
        return {"error": f"Error during analysis pipeline: {str(e)}", "status_code": 500}

    return result


@app.post("/inspect-upload")
async def inspect_upload(file: UploadFile = File(...)):
    """
    Inspect an uploaded MAT file to detect potential hyperspectral cube variables.
    Returns available cube candidates for user selection.
    """
    save_path = None
    try:
        safe_filename = _sanitize_upload_filename(file.filename)
        if not safe_filename:
            return JSONResponse({"error": "No file name provided"}, status_code=400)
        
        ext = os.path.splitext(safe_filename)[1].lower().lstrip(".")
        if ext != "mat":
            return JSONResponse(
                {"error": "This application requires a .mat file"},
                status_code=400,
            )
        
        # Save uploaded file temporarily using a unique filename to avoid collisions
        os.makedirs(UPLOAD_DIR, exist_ok=True)
        save_path = os.path.join(UPLOAD_DIR, f"{uuid.uuid4().hex}_{safe_filename}")
        try:
            file.file.seek(0)
            with open(save_path, "wb") as f:
                shutil.copyfileobj(file.file, f)
        except Exception as e:
            return JSONResponse(
                {"error": f"Failed to save uploaded file: {str(e)}"},
                status_code=500,
            )
        
        # Inspect the file in worker threadpool so the event loop stays responsive
        try:
            def _inspect():
                mat = _load_mat_file(save_path)
                return detect_hyperspectral_candidates(mat)

            candidates = await run_in_threadpool(_inspect)
            
            if len(candidates) == 0:
                return JSONResponse(
                    {"error": "No valid hyperspectral cubes found in this MAT file"},
                    status_code=400,
                )
            
            # Return inspection results
            return JSONResponse({
                "filename": safe_filename,
                "candidates_count": len(candidates),
                "candidates": candidates,
                "auto_select": len(candidates) == 1,
                "selected_variable": candidates[0]['name'] if len(candidates) == 1 else None,
            })
            
        except ValueError as e:
            return JSONResponse(
                {"error": str(e)},
                status_code=400,
            )
        except Exception as e:
            return JSONResponse(
                {"error": f"Failed to inspect MAT file: {str(e)}"},
                status_code=400,
            )
    
    except Exception as e:
        return JSONResponse(
            {"error": f"Error during file inspection: {str(e)}"},
            status_code=500,
        )
    finally:
        if save_path and os.path.exists(save_path):
            try:
                os.remove(save_path)
            except OSError:
                pass


@app.post("/analyze-demo")
async def analyze_demo(
    algorithm: str = Query("rx"),
    threshold: int = Query(5)
):
    """Endpoint for running the built-in Indian Pines demo dataset."""
    if not os.path.exists(DEMO_DATASET_PATH):
        return JSONResponse(
            {"error": f"Demo dataset not found at {DEMO_DATASET_PATH}. Please ensure the Pines_Dataset.mat file is in the data/Pine_Dataset/ directory."},
            status_code=404
        )
    
    try:
        result = await run_in_threadpool(
            process_pipeline,
            DEMO_DATASET_PATH,
            "Pines_Dataset.mat",
            algorithm,
            threshold,
            "indian_pines_corrected",
        )
        if "error" in result:
            return JSONResponse({"error": result["error"]}, status_code=result.get("status_code", 400))
        return JSONResponse(result)
    except Exception as e:
        return JSONResponse(
            {"error": f"Error processing demo dataset: {str(e)}"},
            status_code=500
        )


@app.post("/analyze-upload")
async def analyze_upload(
    file: UploadFile = File(...),
    algorithm: str = Query("rx"),
    threshold: int = Query(5),
    variable_name: str = Query(None),
):
    """Endpoint for uploading and analyzing a custom dataset."""
    save_path = None
    try:
        safe_filename = _sanitize_upload_filename(file.filename)
        if not safe_filename:
            return JSONResponse(
                {"error": "No file name provided"},
                status_code=400,
            )
        
        ext = os.path.splitext(safe_filename)[1].lower().lstrip(".")

        # Reject RGB images clearly
        if ext in ["png", "jpg", "jpeg", "tiff", "tif", "bmp", "gif"]:
            return JSONResponse(
                {
                    "error": "This application requires a hyperspectral .mat file. Standard RGB images contain only three colour channels and cannot provide the required spectral information."
                },
                status_code=400,
            )

        if ext != "mat":
            return JSONResponse(
                {"error": "This application requires a hyperspectral .mat file. Please upload a .mat file."},
                status_code=400,
            )

        os.makedirs(UPLOAD_DIR, exist_ok=True)
        save_path = os.path.join(UPLOAD_DIR, f"{uuid.uuid4().hex}_{safe_filename}")
        try:
            file.file.seek(0)
            with open(save_path, "wb") as f:
                shutil.copyfileobj(file.file, f)
        except Exception as e:
            return JSONResponse(
                {"error": f"Failed to save uploaded file: {str(e)}"},
                status_code=500,
            )

        result = await run_in_threadpool(
            process_pipeline,
            save_path,
            safe_filename,
            algorithm,
            threshold,
            variable_name,
        )
        if "error" in result:
            return JSONResponse({"error": result["error"]}, status_code=result.get("status_code", 400))
            
        return JSONResponse(result)
    except Exception as e:
        return JSONResponse(
            {"error": f"Unexpected error during upload: {str(e)}"},
            status_code=500,
        )
    finally:
        if save_path and os.path.exists(save_path):
            try:
                os.remove(save_path)
            except OSError:
                pass


# Legacy endpoint for backwards compatibility during testing
@app.post("/upload-image/")
async def upload_image_legacy(
    file: UploadFile = File(...),
    algorithm: str = Query("kmeans"),
    threshold: int = Query(5),
):
    return await analyze_upload(file=file, algorithm=algorithm, threshold=threshold, variable_name=None)


@app.get("/")
async def root():
    return {
        "message": "Hyperspectral Anomaly Detection Backend API",
        "status": "running",
    }

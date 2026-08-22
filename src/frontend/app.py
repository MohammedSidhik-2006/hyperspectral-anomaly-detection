import streamlit as st
import requests
import base64

import pandas as pd

st.set_page_config(
    page_title="Hyperspectral Agricultural Scene Analyzer",
    page_icon="🔬",
    layout="centered",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

*, *::before, *::after { box-sizing: border-box; }

html, body, [data-testid="stAppViewContainer"] {
    background: #0e0e0e !important;
    font-family: 'Inter', sans-serif;
    color: #e0e0e0;
}

[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"],
#MainMenu, footer { display: none !important; }

[data-testid="stAppViewContainer"] > .main > .block-container {
    max-width: 680px !important;
    padding: 3.5rem 1.5rem 4rem !important;
}

h1 { font-size: 2.2rem !important; font-weight: 700 !important; color: #ffffff !important; letter-spacing: -0.02em !important; line-height: 1.15 !important; margin-bottom: 0.5rem !important; }
.subtitle { font-size: 0.875rem; color: #6b7280; margin-bottom: 2rem; line-height: 1.5; }

[data-testid="stFileUploader"] { background: #1a1a1a !important; border: 1px solid #2e2e2e !important; border-radius: 10px !important; padding: 0.25rem 0.5rem !important; transition: border-color 0.2s; }
[data-testid="stFileUploader"]:hover { border-color: #4b5563 !important; }
[data-testid="stFileUploader"] label { display: none !important; }
[data-testid="stFileUploaderDropzone"] { background: transparent !important; border: none !important; padding: 0.75rem 0.5rem !important; }
[data-testid="stFileUploaderDropzoneInstructions"] > div > span { color: #e0e0e0 !important; font-size: 0.9rem !important; font-weight: 600 !important; }

[data-testid="stButton"] > button[kind="primary"] { background: #1d4ed8 !important; border: none !important; border-radius: 8px !important; color: #ffffff !important; font-weight: 600 !important; font-size: 0.9rem !important; padding: 0.65rem 2rem !important; width: 100% !important; }
[data-testid="stButton"] > button[kind="primary"]:hover { background: #2563eb !important; }
[data-testid="stButton"] > button[kind="secondary"] { width: 100% !important; }

.result-title { font-size: 0.72rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase; color: #6b7280; margin-bottom: 0.6rem; display: block; }
.meta-strip { background: #1a1a1a; border: 1px solid #2e2e2e; border-radius: 8px; padding: 0.75rem 1.25rem; display: flex; gap: 2rem; margin-top: 1.5rem; flex-wrap: wrap; }
.meta-item-key { font-size: 0.65rem; text-transform: uppercase; letter-spacing: 0.08em; color: #4b5563; margin-bottom: 0.2rem; }
.meta-item-val { font-size: 0.85rem; font-weight: 500; color: #d1d5db; }

hr { border: none !important; border-top: 1px solid #1f1f1f !important; margin: 2rem 0 !important; }
[data-testid="stImage"] img { border-radius: 8px !important; border: 1px solid #2e2e2e !important; width: 100% !important; }

::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-track { background: #0e0e0e; }
::-webkit-scrollbar-thumb { background: #2e2e2e; border-radius: 3px; }
</style>
""", unsafe_allow_html=True)

st.title("Hyperspectral Agricultural Scene Analyzer")
st.markdown('<p class="subtitle">Indian Pines — Hyperspectral Analysis & Candidate Anomaly Detection</p>', unsafe_allow_html=True)

API_URL = "http://localhost:8000"

def display_image(img_base64, caption=None):
    """
    Helper function to safely display base64 encoded images with error handling.
    """
    if not img_base64:
        st.error("No image data provided")
        return
    
    try:
        import io
        from PIL import Image
        
        # Decode base64
        if not isinstance(img_base64, str):
            st.error("Invalid image data format")
            return
            
        try:
            img_bytes = base64.b64decode(img_base64)
        except Exception as e:
            st.error(f"Failed to decode image data: {str(e)}")
            return
        
        # Open image
        try:
            img = Image.open(io.BytesIO(img_bytes))
        except Exception as e:
            st.error(f"Failed to open image: {str(e)}")
            return
        
        # Display image
        try:
            if caption:
                st.image(img, caption=caption, width=680)
            else:
                st.image(img, width=680)
        except Exception as e:
            st.error(f"Failed to display image: {str(e)}")
            
    except Exception as e:
        st.error(f"Unexpected error displaying image: {str(e)}")

# -- Session State Init --
if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None
if "current_threshold" not in st.session_state:
    st.session_state.current_threshold = 5
if "kmeans_result" not in st.session_state:
    st.session_state.kmeans_result = None
if "active_source" not in st.session_state:
    st.session_state.active_source = None  # "demo" or "upload"
if "uploaded_file_bytes" not in st.session_state:
    st.session_state.uploaded_file_bytes = None
if "uploaded_file_name" not in st.session_state:
    st.session_state.uploaded_file_name = None

def run_backend_analysis(algorithm="rx", threshold=5, is_demo=True, file_bytes=None, file_name=None):
    """
    Call backend API with proper error handling and validation.
    Returns tuple: (result_dict or None, error_message or None)
    """
    params = {"algorithm": algorithm, "threshold": threshold}
    try:
        if is_demo:
            resp = requests.post(f"{API_URL}/analyze-demo", params=params, timeout=180)
        else:
            if file_bytes is None or file_name is None:
                return None, "File data is missing. Please upload a file."
            files = {"file": (file_name, file_bytes, "application/octet-stream")}
            resp = requests.post(f"{API_URL}/analyze-upload", files=files, params=params, timeout=180)
            
        if resp.status_code == 200:
            try:
                data = resp.json()
                # Validate response contains required fields
                if not isinstance(data, dict):
                    return None, "Invalid response format from backend."
                if "error" in data and data["error"]:
                    return None, data["error"]
                return data, None
            except ValueError as e:
                return None, f"Backend returned invalid JSON: {str(e)}"
        else:
            try:
                error_data = resp.json()
                error_msg = error_data.get("error", f"HTTP {resp.status_code}: Processing failed.")
                return None, error_msg
            except Exception:
                return None, f"HTTP Error {resp.status_code}: {resp.reason}"
    except requests.exceptions.Timeout:
        return None, "Request timeout. The analysis is taking too long. Please try with a smaller file or lower threshold."
    except requests.exceptions.ConnectionError:
        return None, "Cannot reach backend. Ensure the FastAPI server is running on http://localhost:8000"
    except requests.exceptions.RequestException as e:
        return None, f"Network error: {str(e)}"
    except Exception as e:
        return None, f"Unexpected error: {str(e)}"

# ── SECTION 1 — DATASET INPUT ──────────────────────────────────────────────────
st.markdown('<span class="result-title">SECTION 1: DATASET INPUT</span>', unsafe_allow_html=True)

col1, col2 = st.columns([1, 1])
with col1:
    if st.button("Analyze Indian Pines Dataset", type="primary"):
        with st.spinner("Analyzing hyperspectral cube..."):
            res, err = run_backend_analysis(is_demo=True, threshold=st.session_state.current_threshold)
            if err:
                st.error(err)
            else:
                st.session_state.analysis_result = res
                st.session_state.active_source = "demo"
                st.session_state.kmeans_result = None
                
with col2:
    uploaded_file = st.file_uploader("Upload Compatible .mat File", type=["mat"], label_visibility="collapsed")
    if uploaded_file is not None:
        if st.button("Analyze Uploaded File", type="primary"):
            with st.spinner("Analyzing hyperspectral cube..."):
                file_bytes = uploaded_file.getvalue()
                res, err = run_backend_analysis(
                    is_demo=False, 
                    threshold=st.session_state.current_threshold,
                    file_bytes=file_bytes,
                    file_name=uploaded_file.name
                )
                if err:
                    st.error(err)
                else:
                    st.session_state.analysis_result = res
                    st.session_state.active_source = "upload"
                    st.session_state.uploaded_file_bytes = file_bytes
                    st.session_state.uploaded_file_name = uploaded_file.name
                    st.session_state.kmeans_result = None

if st.session_state.analysis_result is None:
    st.info("No dataset analyzed yet. Please run an analysis above.")
    st.stop()

res = st.session_state.analysis_result

# Validate response structure
if not isinstance(res, dict):
    st.error("Invalid response structure from backend")
    st.stop()

if "metadata" not in res:
    st.error("Missing metadata in response")
    st.stop()

meta = res["metadata"]

# ── SECTION 2 — DATASET INFORMATION ──────────────────────────────────────────
st.markdown("<hr>", unsafe_allow_html=True)
st.markdown('<span class="result-title">SECTION 2: DATASET INFORMATION</span>', unsafe_allow_html=True)
try:
    st.markdown(f"""
<div class="meta-strip">
    <div><div class="meta-item-key">Dataset</div><div class="meta-item-val">{res.get("filename", "Unknown")}</div></div>
    <div><div class="meta-item-key">Spatial Dimensions</div><div class="meta-item-val">{meta.get("height", "?")} × {meta.get("width", "?")}</div></div>
    <div><div class="meta-item-key">Spectral Bands</div><div class="meta-item-val">{meta.get("bands", "?")}</div></div>
    <div><div class="meta-item-key">Data Type</div><div class="meta-item-val">{meta.get("dtype", "?")}</div></div>
    <div><div class="meta-item-key">Min / Max</div><div class="meta-item-val">{meta.get("min", "?")} / {meta.get("max", "?")}</div></div>
</div>
""", unsafe_allow_html=True)
except Exception as e:
    st.error(f"Error displaying metadata: {str(e)}")

# ── SECTION 3 — FALSE-COLOUR SCENE ───────────────────────────────────────────
st.markdown("<hr>", unsafe_allow_html=True)
st.markdown('<span class="result-title">SECTION 3: FALSE-COLOUR SCENE</span>', unsafe_allow_html=True)
st.markdown('<p style="font-size:0.85rem; color:#9ca3af; margin-bottom:1rem;">Generated from selected hyperspectral bands.</p>', unsafe_allow_html=True)
if "false_color_image" in res:
    display_image(res["false_color_image"])
else:
    st.error("False-color image not available in response")

# ── SECTION 4 — RX ANOMALY SCORE MAP ─────────────────────────────────────────
st.markdown("<hr>", unsafe_allow_html=True)
st.markdown('<span class="result-title">SECTION 4: RX ANOMALY SCORE MAP</span>', unsafe_allow_html=True)
st.markdown('<p style="font-size:0.85rem; color:#9ca3af; margin-bottom:1rem;">Continuous RX score calculation representing Mahalanobis distance from background.</p>', unsafe_allow_html=True)
if "rx_scores_image" in res:
    display_image(res["rx_scores_image"])
else:
    st.error("RX scores image not available")

# ── SECTION 5 — CANDIDATE ANOMALY MASK ───────────────────────────────────────
st.markdown("<hr>", unsafe_allow_html=True)
st.markdown('<span class="result-title">SECTION 5: CANDIDATE ANOMALY MASK</span>', unsafe_allow_html=True)
st.markdown('<p style="font-size:0.85rem; color:#9ca3af; margin-bottom:1rem;">Binary mask of pixels exceeding the anomaly threshold.</p>', unsafe_allow_html=True)

new_threshold = st.slider("Anomaly Threshold (%)", min_value=1, max_value=20, value=st.session_state.current_threshold, step=1)
if new_threshold != st.session_state.current_threshold:
    st.session_state.current_threshold = new_threshold
    with st.spinner("Recalculating with new threshold..."):
        is_demo = (st.session_state.active_source == "demo")
        updated_res, err = run_backend_analysis(
            is_demo=is_demo, 
            threshold=new_threshold,
            file_bytes=st.session_state.uploaded_file_bytes,
            file_name=st.session_state.uploaded_file_name
        )
        if err:
            st.error(err)
        else:
            st.session_state.analysis_result = updated_res
            st.rerun()

if "anomaly_mask_image" in res:
    display_image(res["anomaly_mask_image"])
else:
    st.error("Anomaly mask image not available")

# ── SECTION 6 — SPATIAL REFINEMENT ───────────────────────────────────────────
st.markdown("<hr>", unsafe_allow_html=True)
st.markdown('<span class="result-title">SECTION 6: SPATIAL REFINEMENT</span>', unsafe_allow_html=True)
st.markdown('<p style="font-size:0.85rem; color:#9ca3af; margin-bottom:1rem;">OpenCV morphological operations to remove noise and connect regions.</p>', unsafe_allow_html=True)
if "refined_mask_image" in res:
    display_image(res["refined_mask_image"])
else:
    st.error("Refined mask image not available")

# ── SECTION 7 — DETECTED CANDIDATE REGIONS ───────────────────────────────────
st.markdown("<hr>", unsafe_allow_html=True)
st.markdown('<span class="result-title">SECTION 7: DETECTED CANDIDATE REGIONS</span>', unsafe_allow_html=True)
if "overlay_image" in res:
    display_image(res["overlay_image"])
else:
    st.error("Overlay image not available")

regions = res.get("regions", [])
if regions:
    # Validate region data
    valid_regions = []
    for r in regions:
        if not isinstance(r, dict):
            continue
        # Check required fields
        required_fields = ["id", "area", "mean_score", "max_score", "centroid", "spectral_signature", "background_signature"]
        if all(field in r for field in required_fields):
            valid_regions.append(r)
    
    if valid_regions:
        df = pd.DataFrame([{
            "Region ID": r["id"],
            "Area": r["area"],
            "Mean RX Score": f"{float(r['mean_score']):.2f}",
            "Maximum RX Score": f"{float(r['max_score']):.2f}",
            "Centroid": f"({float(r['centroid'][0]):.1f}, {float(r['centroid'][1]):.1f})"
        } for r in valid_regions])
        st.dataframe(df, use_container_width=True, hide_index=True)
        
        # ── SECTION 8 — REGION INSPECTION ────────────────────────────────────────────
        st.markdown("<hr>", unsafe_allow_html=True)
        st.markdown('<span class="result-title">SECTION 8: REGION INSPECTION</span>', unsafe_allow_html=True)
        
        region_options = [f"Region #{r['id']}" for r in valid_regions]
        selected_region_label = st.selectbox("Select a detected region to inspect:", region_options)
        selected_idx = region_options.index(selected_region_label)
        selected_region = valid_regions[selected_idx]
        
        # ── SECTION 9 — SPECTRAL SIGNATURE ANALYSIS ──────────────────────────────────
        st.markdown("<hr>", unsafe_allow_html=True)
        st.markdown('<span class="result-title">SECTION 9: SPECTRAL SIGNATURE ANALYSIS</span>', unsafe_allow_html=True)
        st.markdown(f"**{selected_region_label} Spectral Response vs Scene Background**")
        
        try:
            region_sig = selected_region.get("spectral_signature", [])
            bg_sig = selected_region.get("background_signature", [])
            
            if region_sig and bg_sig and len(region_sig) == len(bg_sig):
                sig_data = pd.DataFrame({
                    "Spectral Band": range(len(region_sig)),
                    "Candidate Region": [float(x) for x in region_sig],
                    "Background Reference": [float(x) for x in bg_sig]
                }).set_index("Spectral Band")
                
                st.line_chart(sig_data)
            else:
                st.warning("Spectral signature data is invalid or empty.")
        except Exception as e:
            st.error(f"Error displaying spectral signature: {str(e)}")
    else:
        st.warning("No valid candidate regions were detected. Try adjusting the threshold.")
else:
    st.info("No candidate regions were detected at this threshold.")

# ── SECTION 10 — OPTIONAL K-MEANS ────────────────────────────────────────────
st.markdown("<hr>", unsafe_allow_html=True)
st.markdown('<span class="result-title">SECTION 10: OPTIONAL SCENE SEGMENTATION</span>', unsafe_allow_html=True)

if st.button("Run K-Means Segmentation"):
    with st.spinner("Running K-Means..."):
        is_demo = (st.session_state.active_source == "demo")
        k_res, k_err = run_backend_analysis(
            algorithm="kmeans", 
            is_demo=is_demo,
            file_bytes=st.session_state.uploaded_file_bytes,
            file_name=st.session_state.uploaded_file_name
        )
        if k_err:
            st.error(k_err)
        else:
            st.session_state.kmeans_result = k_res
            st.success("K-Means segmentation complete!")

if st.session_state.kmeans_result:
    if "cluster_map_image" in st.session_state.kmeans_result:
        display_image(st.session_state.kmeans_result["cluster_map_image"], caption="K-Means Cluster Map")
    else:
        st.warning("Cluster map image not available in K-Means result")

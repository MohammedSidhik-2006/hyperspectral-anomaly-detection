import base64
import html
import io
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import streamlit as st

st.set_page_config(
    page_title="Hyperspectral Field Anomaly Explorer",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

*, *::before, *::after { box-sizing: border-box; }

html, body, [data-testid="stAppViewContainer"] {
    background: #0b0f17 !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    color: #e5e7eb;
}

[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"],
#MainMenu, footer { display: none !important; }

[data-testid="stAppViewContainer"] > .main > .block-container {
    max-width: 1520px !important;
    padding: 1.5rem 2rem 2.5rem !important;
}

.app-header {
    border-bottom: 1px solid #1e293b;
    padding-bottom: 1.1rem;
    margin-bottom: 1.5rem;
}
.app-title {
    font-size: 1.7rem;
    font-weight: 700;
    color: #f8fafc;
    letter-spacing: -0.02em;
    margin-bottom: 0.25rem;
}
.app-subtitle {
    font-size: 0.92rem;
    color: #94a3b8;
}

.kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 0.85rem;
    margin-bottom: 1.25rem;
}
.kpi-card {
    background: #111827;
    border: 1px solid #1f2937;
    border-radius: 10px;
    padding: 0.9rem 1rem;
}
.kpi-label {
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #94a3b8;
    margin-bottom: 0.35rem;
}
.kpi-value {
    font-size: 1.05rem;
    font-weight: 600;
    color: #f8fafc;
}

.summary-banner {
    background: linear-gradient(135deg, #111827 0%, #0f172a 100%);
    border: 1px solid #1e3a5f;
    border-radius: 10px;
    padding: 1rem 1.25rem;
    margin-bottom: 1.25rem;
}
.summary-title {
    font-size: 0.95rem;
    font-weight: 600;
    color: #f8fafc;
    margin-bottom: 0.3rem;
}
.summary-text {
    font-size: 0.88rem;
    color: #cbd5e1;
    line-height: 1.5;
}

.severity-pill {
    display: inline-block;
    padding: 0.18rem 0.6rem;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 600;
    letter-spacing: 0.02em;
}
.sev-high { background: rgba(239, 68, 68, 0.18); color: #fca5a5; border: 1px solid rgba(239, 68, 68, 0.45); }
.sev-moderate { background: rgba(245, 158, 11, 0.18); color: #fcd34d; border: 1px solid rgba(245, 158, 11, 0.45); }
.sev-low { background: rgba(56, 189, 248, 0.18); color: #7dd3fc; border: 1px solid rgba(56, 189, 248, 0.45); }

.legend-row {
    display: flex;
    gap: 1rem;
    flex-wrap: wrap;
    font-size: 0.8rem;
    color: #cbd5e1;
    margin: 0.4rem 0 0.75rem;
}
.legend-dot {
    display: inline-block;
    width: 10px;
    height: 10px;
    border-radius: 3px;
    margin-right: 0.35rem;
    vertical-align: middle;
}

[data-testid="stImage"] img {
    border-radius: 8px !important;
    border: 1px solid #1e293b !important;
}

[data-testid="stButton"] > button {
    border-radius: 8px !important;
    font-weight: 600 !important;
    transition: all 0.15s ease !important;
}
[data-testid="stButton"] > button[kind="primary"] {
    background: #2563eb !important;
    color: #ffffff !important;
    border: 1px solid #3b82f6 !important;
}
[data-testid="stButton"] > button[kind="primary"]:hover {
    background: #1d4ed8 !important;
}
[data-testid="stButton"] > button[kind="secondary"] {
    background: #111827 !important;
    color: #cbd5e1 !important;
    border: 1px solid #1f2937 !important;
}
[data-testid="stButton"] > button[kind="secondary"]:hover {
    background: #1f2937 !important;
    color: #ffffff !important;
}

[data-testid="stFileUploader"] {
    background: #111827 !important;
    border: 1px dashed #334155 !important;
    border-radius: 10px !important;
    padding: 0.75rem 1rem !important;
}
[data-testid="stFileUploader"] label { display: none !important; }

[data-testid="stVerticalBlockBorderWrapper"] {
    background: #111827 !important;
    border-color: #1f2937 !important;
    border-radius: 10px !important;
}

h1, h2, h3, h4 { color: #f8fafc !important; }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# Constants & Backend Helpers
# ============================================================================

API_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")


@st.cache_resource
def get_http_session():
    """Create a persistent HTTP session with connection pooling and safe connect retries."""
    session = requests.Session()
    retry = Retry(total=1, connect=1, read=0, backoff_factor=0.1)
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session


def check_backend_health():
    """Check if analysis service is reachable."""
    try:
        resp = get_http_session().get(f"{API_URL}/", timeout=3)
        return resp.status_code == 200
    except Exception:
        return False


def format_num(val):
    """Format numeric metadata values without truncating fractional floats to 0."""
    if not isinstance(val, (int, float)):
        return str(val)
    if float(val).is_integer():
        return str(int(val))
    return f"{val:.4g}"


def decode_base64_image(img_base64):
    """Decode base64 PNG string into a PIL Image."""
    if not img_base64:
        return None
    img_bytes = base64.b64decode(img_base64)
    return Image.open(io.BytesIO(img_bytes)).convert("RGB")


def display_image(img_base64, caption=None):
    """Safely display base64 encoded image."""
    if not img_base64:
        return False
    try:
        img = decode_base64_image(img_base64)
        st.image(img, caption=caption, use_column_width=True)
        return True
    except Exception as e:
        st.error(f"Unable to render image: {str(e)}")
        return False


def inspect_uploaded_file(file_bytes, file_name):
    """Inspect an uploaded .mat file for valid hyperspectral cube variables."""
    if file_bytes is None or not file_name:
        return None, "File data is missing."
    try:
        files = {"file": (file_name, file_bytes, "application/octet-stream")}
        resp = get_http_session().post(f"{API_URL}/inspect-upload", files=files, timeout=60)
        if resp.status_code == 200:
            data = resp.json()
            if "error" in data and data["error"]:
                return None, data["error"]
            return data, None
        try:
            error_data = resp.json()
            return None, error_data.get("error", f"Request failed ({resp.status_code})")
        except Exception:
            return None, f"Unable to inspect file ({resp.status_code})"
    except requests.exceptions.Timeout:
        return None, "File inspection timed out. Try a smaller .mat file."
    except requests.exceptions.ConnectionError:
        return None, "Analysis service is currently unavailable. Please start the application and try again."
    except Exception as e:
        return None, f"Error inspecting file: {str(e)}"


def run_backend_analysis(algorithm="rx", threshold=5, is_demo=True, file_bytes=None, file_name=None, variable_name=None):
    """Run hyperspectral analysis via backend API with clear error handling."""
    params = {"algorithm": algorithm, "threshold": threshold}
    if variable_name:
        params["variable_name"] = variable_name
    try:
        session = get_http_session()
        if is_demo:
            resp = session.post(f"{API_URL}/analyze-demo", params=params, timeout=180)
        else:
            if file_bytes is None or file_name is None:
                return None, "File data is missing."
            files = {"file": (file_name, file_bytes, "application/octet-stream")}
            resp = session.post(f"{API_URL}/analyze-upload", files=files, params=params, timeout=180)

        if resp.status_code == 200:
            try:
                data = resp.json()
                if "error" in data and data["error"]:
                    return None, data["error"]
                return data, None
            except ValueError:
                return None, "Received an unreadable response from the analysis service."
        try:
            error_data = resp.json()
            return None, error_data.get("error", f"Analysis failed ({resp.status_code})")
        except Exception:
            return None, f"Analysis failed ({resp.status_code}: {resp.reason})"
    except requests.exceptions.Timeout:
        return None, "Analysis timed out. Try a smaller dataset or higher sensitivity setting."
    except requests.exceptions.ConnectionError:
        return None, "Analysis service is currently unavailable. Please ensure the application is running."
    except Exception as e:
        return None, f"Error: {str(e)}"


def enrich_region(region, height, width, baseline_median):
    """Ensure region has severity, location, area_percent, contrast, and peak diff metadata."""
    r = dict(region)
    cx, cy = float(r["centroid"][0]), float(r["centroid"][1])
    total_px = max(int(height) * int(width), 1)

    if "area_percent" not in r:
        r["area_percent"] = round(100.0 * float(r["area"]) / total_px, 2)

    if "contrast_ratio" not in r:
        base = baseline_median if baseline_median and baseline_median > 0 else max(float(r["mean_score"]) * 0.25, 1.0)
        r["contrast_ratio"] = round(float(r["max_score"]) / max(base, 1e-6), 2)

    if "severity" not in r:
        ratio = r["contrast_ratio"]
        r["severity"] = "High" if ratio >= 6.0 else ("Moderate" if ratio >= 2.8 else "Low")

    if "location_label" not in r:
        nx = cx / max(width, 1)
        ny = cy / max(height, 1)
        v = "North" if ny < 0.33 else ("South" if ny > 0.67 else "Middle")
        h = "West" if nx < 0.33 else ("East" if nx > 0.67 else "Center")
        if v == "Middle" and h == "Center":
            r["location_label"] = "Center"
        elif v == "Middle":
            r["location_label"] = h
        elif h == "Center":
            r["location_label"] = v
        else:
            r["location_label"] = f"{v}-{h}"

    if "peak_diff_band" not in r or "diff_direction" not in r:
        reg_sig = np.asarray(r.get("spectral_signature", []), dtype=np.float64)
        bg_sig = np.asarray(r.get("background_signature", []), dtype=np.float64)
        if reg_sig.size > 0 and reg_sig.size == bg_sig.size:
            diff = reg_sig - bg_sig
            idx = int(np.argmax(np.abs(diff)))
            r["peak_diff_band"] = idx
            r["diff_direction"] = "higher" if diff[idx] >= 0 else "lower"
        else:
            r["peak_diff_band"] = 0
            r["diff_direction"] = "higher"

    return r


def render_focused_zone_views(false_color_b64, region, scene_w, scene_h):
    """
    Create two crisp PIL images for a selected region:
    1) Full scene locator with non-selected areas gently dimmed and selected box highlighted
    2) Zoomed-in crop around the selected region
    """
    fc_img = decode_base64_image(false_color_b64)
    if fc_img is None:
        return None, None

    img_w, img_h = fc_img.size
    sx = img_w / max(scene_w, 1)
    sy = img_h / max(scene_h, 1)

    rx, ry, rw, rh = [float(v) for v in region["bbox"]]
    x1 = max(0, int(round(rx * sx)))
    y1 = max(0, int(round(ry * sy)))
    x2 = min(img_w - 1, max(x1 + 2, int(round((rx + rw) * sx))))
    y2 = min(img_h - 1, max(y1 + 2, int(round((ry + rh) * sy))))

    # Dim background slightly so the chosen zone stands out clearly
    arr = np.asarray(fc_img, dtype=np.float32)
    dimmed = (arr * 0.45).astype(np.uint8)
    dimmed[y1:y2 + 1, x1:x2 + 1] = arr[y1:y2 + 1, x1:x2 + 1].astype(np.uint8)
    locator = Image.fromarray(dimmed).resize((520, 520), Image.Resampling.NEAREST)

    lx1 = int(round(x1 * 520 / img_w))
    ly1 = int(round(y1 * 520 / img_h))
    lx2 = int(round((x2 + 1) * 520 / img_w))
    ly2 = int(round((y2 + 1) * 520 / img_h))

    sev_rgb = {
        "High": (239, 48, 48),
        "Moderate": (245, 158, 11),
        "Low": (56, 189, 248),
    }.get(region.get("severity", "High"), (56, 189, 248))

    draw = ImageDraw.Draw(locator)
    draw.rectangle([lx1, ly1, lx2, ly2], outline=sev_rgb, width=3)

    # Zoomed crop with surrounding field context
    pad_x = max(int(round(max(rw, 12) * sx * 1.4)), 16)
    pad_y = max(int(round(max(rh, 12) * sy * 1.4)), 16)
    cx1 = max(0, x1 - pad_x)
    cy1 = max(0, y1 - pad_y)
    cx2 = min(img_w, x2 + 1 + pad_x)
    cy2 = min(img_h, y2 + 1 + pad_y)

    crop = fc_img.crop((cx1, cy1, cx2, cy2))
    cw, ch = crop.size
    zoom_img = crop.resize((360, max(120, int(round(360 * ch / max(cw, 1))))), Image.Resampling.NEAREST)
    zw, zh = zoom_img.size
    zx1 = int(round((x1 - cx1) * zw / max(cw, 1)))
    zy1 = int(round((y1 - cy1) * zh / max(ch, 1)))
    zx2 = int(round((x2 + 1 - cx1) * zw / max(cw, 1)))
    zy2 = int(round((y2 + 1 - cy1) * zh / max(ch, 1)))
    zdraw = ImageDraw.Draw(zoom_img)
    zdraw.rectangle([zx1, zy1, zx2, zy2], outline=sev_rgb, width=3)

    return locator, zoom_img


def plot_spectral_signature(region_sig, bg_sig, region_id, show_difference=False):
    """Render a dark-themed Matplotlib spectral signature comparison (zero Vega-Lite warnings)."""
    reg = np.asarray(region_sig, dtype=np.float64)
    bg = np.asarray(bg_sig, dtype=np.float64)
    bands = np.arange(len(reg))
    diff = reg - bg
    peak_band = int(np.argmax(np.abs(diff))) if len(diff) > 0 else 0

    if show_difference:
        fig, (ax1, ax2) = plt.subplots(
            2, 1, figsize=(7.5, 5.2), dpi=130, sharex=True,
            gridspec_kw={"height_ratios": [2, 1.15]},
            layout="constrained",
        )
    else:
        fig, ax1 = plt.subplots(figsize=(7.2, 3.6), dpi=130, layout="constrained")
        ax2 = None

    fig.patch.set_facecolor("#111827")
    axes = [ax1] + ([ax2] if ax2 is not None else [])
    for ax in axes:
        ax.set_facecolor("#0f172a")
        ax.tick_params(colors="#94a3b8", labelsize=8.5)
        ax.grid(color="#1e293b", linestyle="--", linewidth=0.6, alpha=0.8)
        for spine in ax.spines.values():
            spine.set_color("#334155")

    ax1.plot(bands, bg, color="#34d399", linestyle="--", linewidth=1.6, label="Field Average (Baseline)")
    ax1.plot(bands, reg, color="#38bdf8", linewidth=2.0, label=f"Zone #{region_id}")
    ax1.fill_between(bands, bg, reg, color="#38bdf8", alpha=0.14)
    if len(bands) > 0:
        ax1.axvline(peak_band, color="#f59e0b", linestyle=":", linewidth=1.2, alpha=0.85,
                    label=f"Max Difference (Band {peak_band})")
    ax1.set_ylabel("Normalized Intensity", color="#cbd5e1", fontsize=9)
    ax1.set_title(f"Spectral Profile: Zone #{region_id} vs Field Baseline", color="#f8fafc", fontsize=10.5, pad=8)
    ax1.legend(loc="upper right", facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8)

    if ax2 is not None:
        ax2.axhline(0, color="#64748b", linewidth=1.0)
        ax2.fill_between(bands, 0, diff, where=(diff >= 0), color="#38bdf8", alpha=0.35, label="Higher than field")
        ax2.fill_between(bands, 0, diff, where=(diff < 0), color="#f87171", alpha=0.35, label="Lower than field")
        ax2.plot(bands, diff, color="#e2e8f0", linewidth=1.1)
        ax2.set_ylabel("Difference", color="#cbd5e1", fontsize=9)
        ax2.set_xlabel("Spectral Band Index", color="#cbd5e1", fontsize=9)
        ax2.legend(loc="upper right", facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=7.5)
    else:
        ax1.set_xlabel("Spectral Band Index", color="#cbd5e1", fontsize=9)

    return fig


# ============================================================================
# Session State Initialization
# ============================================================================

defaults = {
    "analysis_result": None,
    "current_threshold": 5,
    "kmeans_result": None,
    "active_source": None,
    "uploaded_file_bytes": None,
    "uploaded_file_name": None,
    "selected_variable_name": None,
    "inspected_file_key": None,
    "upload_candidates": [],
    "upload_inspect_error": None,
    "active_tab": "overview",
    "selected_region_id": None,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


def _set_active_tab(tab_id):
    st.session_state.active_tab = tab_id


# ============================================================================
# Header & Service Availability Guard
# ============================================================================

st.markdown("""
<div class="app-header">
    <div class="app-title">Hyperspectral Field Anomaly Explorer</div>
    <div class="app-subtitle">Detect unusual crop or soil zones, inspect affected areas, and compare spectral signatures</div>
</div>
""", unsafe_allow_html=True)

if not check_backend_health():
    st.error("The analysis service is currently offline. Please start the application and refresh this page.")
    st.stop()

# ============================================================================
# Dataset Selection Workspace
# ============================================================================

with st.container(border=True):
    col1, col2 = st.columns([1.3, 1])

    with col1:
        st.markdown("#### Upload Custom Field Dataset")
        st.caption("Select a hyperspectral `.mat` cube (height × width × spectral bands)")
        uploaded_file = st.file_uploader("Upload Hyperspectral Data (.mat)", type=["mat"], label_visibility="collapsed")

    with col2:
        st.markdown("#### Sample Dataset")
        st.caption("Run instant inspection on the built-in Indian Pines agricultural scene (145×145, 200 bands)")
        if st.button("📊 Analyze Indian Pines", type="primary"):
            with st.spinner("Analyzing Indian Pines field scene..."):
                res, err = run_backend_analysis(is_demo=True, threshold=st.session_state.current_threshold)
                if err:
                    st.error(err)
                else:
                    st.session_state.analysis_result = res
                    st.session_state.active_source = "demo"
                    st.session_state.selected_variable_name = res.get("variable_name")
                    st.session_state.kmeans_result = None
                    st.session_state.selected_region_id = None
                    st.session_state.active_tab = "overview"

    if uploaded_file is not None:
        file_key = (uploaded_file.name, uploaded_file.size)
        if st.session_state.inspected_file_key != file_key:
            with st.spinner("Inspecting uploaded .mat file..."):
                insp_data, insp_err = inspect_uploaded_file(uploaded_file.getvalue(), uploaded_file.name)
                st.session_state.inspected_file_key = file_key
                st.session_state.upload_inspect_error = insp_err
                st.session_state.upload_candidates = insp_data.get("candidates", []) if insp_data else []

        st.markdown("---")
        st.markdown(f"**Selected file:** `{uploaded_file.name}`")

        chosen_variable = None
        if st.session_state.upload_inspect_error:
            st.error(st.session_state.upload_inspect_error)
        else:
            candidates = st.session_state.upload_candidates
            if len(candidates) == 1:
                c = candidates[0]
                chosen_variable = c["name"]
                shape_str = " × ".join(str(x) for x in c["shape"])
                st.caption(f"Detected hyperspectral cube: `{chosen_variable}` ({shape_str}, {c['dtype']})")
            elif len(candidates) > 1:
                labels = {
                    f"{c['name']} ({' × '.join(str(x) for x in c['shape'])}, {c['dtype']})": c["name"]
                    for c in candidates
                }
                chosen_label = st.selectbox(
                    "Select Hyperspectral Cube Variable:",
                    options=list(labels.keys()),
                )
                chosen_variable = labels[chosen_label]

            if st.button("🚀 Analyze Uploaded File", type="primary"):
                with st.spinner("Running anomaly detection on uploaded dataset..."):
                    file_bytes = uploaded_file.getvalue()
                    res, err = run_backend_analysis(
                        is_demo=False,
                        threshold=st.session_state.current_threshold,
                        file_bytes=file_bytes,
                        file_name=uploaded_file.name,
                        variable_name=chosen_variable,
                    )
                    if err:
                        st.error(err)
                    else:
                        st.session_state.analysis_result = res
                        st.session_state.active_source = "upload"
                        st.session_state.uploaded_file_bytes = file_bytes
                        st.session_state.uploaded_file_name = uploaded_file.name
                        st.session_state.selected_variable_name = res.get("variable_name") or chosen_variable
                        st.session_state.kmeans_result = None
                        st.session_state.selected_region_id = None
                        st.session_state.active_tab = "overview"
    else:
        st.session_state.inspected_file_key = None
        st.session_state.upload_candidates = []
        st.session_state.upload_inspect_error = None

# ============================================================================
# Empty State
# ============================================================================

if st.session_state.analysis_result is None:
    st.info("Choose the sample Indian Pines dataset or upload your own `.mat` cube above to begin.")
    st.stop()

res = st.session_state.analysis_result
meta = res.get("metadata", {})
scene_h = int(meta.get("height", 1))
scene_w = int(meta.get("width", 1))
baseline_median = res.get("baseline_rx_median")

raw_regions = res.get("regions", [])
valid_regions = [
    enrich_region(r, scene_h, scene_w, baseline_median)
    for r in raw_regions
    if isinstance(r, dict) and all(k in r for k in ["id", "area", "bbox", "centroid", "mean_score", "max_score"])
]

# ============================================================================
# Dataset KPI Strip
# ============================================================================

safe_name = html.escape(str(res.get("filename", "Unknown")))
safe_dtype = html.escape(str(meta.get("dtype", "?")))
st.markdown(f"""
<div class="kpi-grid">
    <div class="kpi-card"><div class="kpi-label">Dataset</div><div class="kpi-value">{safe_name}</div></div>
    <div class="kpi-card"><div class="kpi-label">Scene Size</div><div class="kpi-value">{scene_h} × {scene_w} px</div></div>
    <div class="kpi-card"><div class="kpi-label">Spectral Bands</div><div class="kpi-value">{meta.get("bands", "?")}</div></div>
    <div class="kpi-card"><div class="kpi-label">Data Type</div><div class="kpi-value">{safe_dtype}</div></div>
    <div class="kpi-card"><div class="kpi-label">Signal Range</div><div class="kpi-value">{format_num(meta.get("min", "?"))} – {format_num(meta.get("max", "?"))}</div></div>
</div>
""", unsafe_allow_html=True)

# ============================================================================
# Navigation Tabs
# ============================================================================

tab_names = ["Overview", "Anomaly Map", "Candidate Regions", "Spectral Analysis", "Field Zones"]
tab_ids = ["overview", "rx_detection", "regions", "spectral", "segmentation"]

cols = st.columns(len(tab_names))
for col, name, tab_id in zip(cols, tab_names, tab_ids):
    with col:
        btn_type = "primary" if st.session_state.active_tab == tab_id else "secondary"
        st.button(name, key=f"tab_{tab_id}", type=btn_type, on_click=_set_active_tab, args=(tab_id,))

st.markdown("---")

# ============================================================================
# TAB 1: OVERVIEW
# ============================================================================

if st.session_state.active_tab == "overview":
    total_flagged_px = sum(r["area"] for r in valid_regions)
    affected_pct = 100.0 * total_flagged_px / max(scene_h * scene_w, 1)
    high_count = sum(1 for r in valid_regions if r["severity"] == "High")

    st.markdown(f"""
    <div class="summary-banner">
        <div class="summary-title">Field Inspection Summary</div>
        <div class="summary-text">
            Detected <strong>{len(valid_regions)} distinct candidate anomaly zone(s)</strong> covering
            <strong>{affected_pct:.2f}%</strong> of the scene ({total_flagged_px} pixels), including
            <strong>{high_count} high-priority zone(s)</strong> that differ strongly from the surrounding field average.
        </div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([1.4, 1])
    with col1:
        with st.container(border=True):
            st.markdown("#### False-Color Field Preview")
            if "false_color_image" in res:
                display_image(res["false_color_image"])
            else:
                st.error("Scene preview unavailable.")

    with col2:
        with st.container(border=True):
            st.markdown("#### How to Read This Scene")
            st.markdown(f"""
- **What the image shows:** A false-color composite built from 3 representative spectral bands out of **{meta.get("bands", "?")}** bands. Colors highlight differences in vegetation, moisture, or soil composition.
- **What anomalies mean:** Flagged areas have unusual spectral curves compared to the majority of the field (e.g., crop stress, weeds, bare soil patches, irrigation differences, or roads/structures).
- **Recommended next step:** Open **Candidate Regions** to inspect each flagged zone individually on the map and see its spectral signature.
            """)
            st.button(
                f"🔍 Inspect {len(valid_regions)} Candidate Regions",
                type="primary",
                on_click=_set_active_tab,
                args=("regions",),
            )

# ============================================================================
# TAB 2: ANOMALY MAP (RX DETECTION)
# ============================================================================

elif st.session_state.active_tab == "rx_detection":
    st.markdown("### Anomaly Detection & Sensitivity")
    st.caption("Adjust how aggressively the detector flags unusual pixels. Higher sensitivity % reveals subtler differences; lower % isolates only the strongest hotspots.")

    new_threshold = st.slider(
        "Detection Sensitivity (% of top anomalous pixels)",
        min_value=1,
        max_value=20,
        value=st.session_state.current_threshold,
        step=1,
    )

    if new_threshold != st.session_state.current_threshold:
        with st.spinner("Updating anomaly maps..."):
            is_demo = (st.session_state.active_source == "demo")
            updated_res, err = run_backend_analysis(
                is_demo=is_demo,
                threshold=new_threshold,
                file_bytes=st.session_state.uploaded_file_bytes,
                file_name=st.session_state.uploaded_file_name,
                variable_name=None if is_demo else st.session_state.selected_variable_name,
            )
            if err:
                st.error(err)
            else:
                st.session_state.current_threshold = new_threshold
                st.session_state.analysis_result = updated_res
                res = updated_res
                raw_regions = res.get("regions", [])
                valid_regions = [
                    enrich_region(r, scene_h, scene_w, res.get("baseline_rx_median"))
                    for r in raw_regions
                    if isinstance(r, dict) and all(k in r for k in ["id", "area", "bbox", "centroid", "mean_score", "max_score"])
                ]

    col1, col2, col3 = st.columns(3)
    with col1:
        with st.container(border=True):
            st.markdown("**1. Anomaly Intensity Heatmap**")
            st.caption("Brighter colors = stronger deviation from normal field pixels.")
            if "rx_scores_image" in res:
                display_image(res["rx_scores_image"])
    with col2:
        with st.container(border=True):
            st.markdown("**2. Initial Detection Mask**")
            st.caption("Top sensitivity % pixels before removing isolated noise.")
            if "anomaly_mask_image" in res:
                display_image(res["anomaly_mask_image"])
    with col3:
        with st.container(border=True):
            st.markdown("**3. Cleaned Anomaly Zones**")
            st.caption("Noise-filtered zones used to form candidate regions.")
            if "refined_mask_image" in res:
                display_image(res["refined_mask_image"])

# ============================================================================
# TAB 3: CANDIDATE REGIONS (INTERACTIVE INSPECTOR)
# ============================================================================

elif st.session_state.active_tab == "regions":
    st.markdown("### Candidate Regions Explorer")

    if not valid_regions:
        st.info("No contiguous anomaly regions met the minimum size at this sensitivity. Increase Detection Sensitivity (%) in the Anomaly Map tab to inspect subtler zones.")
    else:
        total_px_area = sum(r["area"] for r in valid_regions)
        affected_pct = 100.0 * total_px_area / max(scene_h * scene_w, 1)
        high_cnt = sum(1 for r in valid_regions if r["severity"] == "High")
        peak_contrast = max(r["contrast_ratio"] for r in valid_regions)

        st.markdown(f"""
        <div class="kpi-grid">
            <div class="kpi-card"><div class="kpi-label">Flagged Zones</div><div class="kpi-value">{len(valid_regions)}</div></div>
            <div class="kpi-card"><div class="kpi-label">High Priority</div><div class="kpi-value">{high_cnt}</div></div>
            <div class="kpi-card"><div class="kpi-label">Affected Area</div><div class="kpi-value">{affected_pct:.2f}% ({total_px_area} px)</div></div>
            <div class="kpi-card"><div class="kpi-label">Peak Contrast</div><div class="kpi-value">{peak_contrast:.1f}× baseline</div></div>
        </div>
        """, unsafe_allow_html=True)

        # Interactive Filter & Selection Controls
        fcol1, fcol2, fcol3 = st.columns([1, 1.3, 1.7])
        with fcol1:
            sev_filter = st.selectbox("Priority Filter", ["All", "High", "Moderate", "Low"])
        filtered_regions = (
            valid_regions if sev_filter == "All"
            else [r for r in valid_regions if r["severity"] == sev_filter]
        )
        if not filtered_regions:
            st.warning(f"No {sev_filter.lower()}-priority regions detected at {st.session_state.current_threshold}% sensitivity.")
            filtered_regions = valid_regions

        with fcol2:
            view_mode = st.radio(
                "Map View",
                ["All Highlighted Zones", "Focus & Zoom Selected Zone"],
                horizontal=True,
            )

        with fcol3:
            label_to_id = {
                f"#{r['id']} • {r['severity']} | {r['location_label']} | {r['area']} px ({r['contrast_ratio']:.1f}×)": r["id"]
                for r in filtered_regions
            }
            option_labels = list(label_to_id.keys())
            region_ids = [r["id"] for r in filtered_regions]
            default_idx = 0
            if st.session_state.selected_region_id in region_ids:
                default_idx = region_ids.index(st.session_state.selected_region_id)

            selected_label = st.selectbox(
                "Inspect Zone",
                options=option_labels,
                index=default_idx,
            )
            selected_id = label_to_id[selected_label]
            st.session_state.selected_region_id = selected_id

        selected_region = next(r for r in filtered_regions if r["id"] == selected_id)

        # Two-column interactive inspection area
        left_col, right_col = st.columns([1.15, 1])

        with left_col:
            with st.container(border=True):
                if view_mode == "All Highlighted Zones":
                    st.markdown("#### Field Anomaly Map (Ranked #1 = Strongest)")
                    st.markdown("""
                    <div class="legend-row">
                        <span><span class="legend-dot" style="background:#ef4444;"></span>High Priority</span>
                        <span><span class="legend-dot" style="background:#f59e0b;"></span>Moderate Priority</span>
                        <span><span class="legend-dot" style="background:#38bdf8;"></span>Low Priority</span>
                    </div>
                    """, unsafe_allow_html=True)
                    if "overlay_image" in res:
                        display_image(res["overlay_image"])
                else:
                    st.markdown(f"#### Focused View — Zone #{selected_region['id']} ({selected_region['location_label']})")
                    locator_img, zoom_img = render_focused_zone_views(
                        res.get("false_color_image"),
                        selected_region,
                        scene_w,
                        scene_h,
                    )
                    if locator_img is not None and zoom_img is not None:
                        z1, z2 = st.columns([1.15, 1])
                        with z1:
                            st.image(locator_img, caption="Position in full field", use_column_width=True)
                        with z2:
                            st.image(zoom_img, caption="Zoomed close-up", use_column_width=True)
                    elif "overlay_image" in res:
                        display_image(res["overlay_image"])

        with right_col:
            with st.container(border=True):
                sev = selected_region["severity"]
                sev_class = f"sev-{sev.lower()}"
                st.markdown(
                    f"#### Zone #{selected_region['id']} Assessment &nbsp; "
                    f"<span class='severity-pill {sev_class}'>{sev} Priority</span>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f"Located in the **{selected_region['location_label']}** section of the field, "
                    f"spanning **{selected_region['area']} pixels** (**{selected_region['area_percent']}%** of scene). "
                    f"Its strongest spectral difference appears at **Band {selected_region['peak_diff_band']}** "
                    f"({selected_region['diff_direction']} reflectance than the surrounding field)."
                )

                m1, m2, m3 = st.columns(3)
                m1.metric("Peak Contrast", f"{selected_region['contrast_ratio']:.1f}×")
                m2.metric("Mean RX Score", f"{selected_region['mean_score']:.1f}")
                m3.metric("Max RX Score", f"{selected_region['max_score']:.1f}")

                bx, by, bw, bh = selected_region["bbox"]
                cx, cy = selected_region["centroid"]
                st.caption(
                    f"Coordinates: Center ({cx:.1f}, {cy:.1f}) • Bounding Box [x={bx}, y={by}, w={bw}, h={bh}]"
                )

                reg_sig = selected_region.get("spectral_signature", [])
                bg_sig = selected_region.get("background_signature", [])
                if reg_sig and bg_sig and len(reg_sig) == len(bg_sig):
                    fig = plot_spectral_signature(reg_sig, bg_sig, selected_region["id"], show_difference=False)
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)

        # Clean summary table of all detected zones
        st.markdown("#### All Detected Zones")
        df = pd.DataFrame([{
            "Zone": f"#{r['id']}",
            "Priority": r["severity"],
            "Location": r["location_label"],
            "Size (px)": r["area"],
            "Field %": f"{r['area_percent']:.2f}%",
            "Contrast": f"{r['contrast_ratio']:.1f}×",
            "Mean Score": round(float(r["mean_score"]), 2),
            "Peak Score": round(float(r["max_score"]), 2),
            "Key Diff Band": f"Band {r['peak_diff_band']} ({r['diff_direction']})",
            "Center (x, y)": f"({float(r['centroid'][0]):.1f}, {float(r['centroid'][1]):.1f})",
        } for r in valid_regions])
        st.dataframe(df, hide_index=True, use_container_width=True)

# ============================================================================
# TAB 4: SPECTRAL ANALYSIS (SCIENTIFIC DEEP-DIVE)
# ============================================================================

elif st.session_state.active_tab == "spectral":
    st.markdown("### Spectral Signature Analysis")
    st.caption("Compare a flagged zone's reflectance spectrum against the field average and identify which bands drive the anomaly.")

    spectral_regions = [
        r for r in valid_regions
        if "spectral_signature" in r and "background_signature" in r
    ]

    if not spectral_regions:
        st.warning("No candidate regions are available at the current sensitivity. Try increasing Detection Sensitivity (%) in the Anomaly Map tab.")
    else:
        label_to_id = {
            f"Zone #{r['id']} — {r['severity']} ({r['location_label']}, {r['area']} px)": r["id"]
            for r in spectral_regions
        }
        option_labels = list(label_to_id.keys())
        region_ids = [r["id"] for r in spectral_regions]
        default_idx = 0
        if st.session_state.selected_region_id in region_ids:
            default_idx = region_ids.index(st.session_state.selected_region_id)

        selected_label = st.selectbox(
            "Select Zone to Inspect:",
            options=option_labels,
            index=default_idx,
        )
        selected_id = label_to_id[selected_label]
        st.session_state.selected_region_id = selected_id
        selected_region = next(r for r in spectral_regions if r["id"] == selected_id)

        col1, col2 = st.columns([2, 1])
        with col1:
            with st.container(border=True):
                region_sig = selected_region.get("spectral_signature", [])
                bg_sig = selected_region.get("background_signature", [])
                if region_sig and bg_sig and len(region_sig) == len(bg_sig):
                    fig = plot_spectral_signature(region_sig, bg_sig, selected_region["id"], show_difference=True)
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)
                else:
                    st.warning("Spectral signature data is unavailable for this zone.")

        with col2:
            with st.container(border=True):
                st.markdown(f"#### Zone #{selected_region['id']} Spectral Summary")
                reg_arr = np.asarray(selected_region.get("spectral_signature", []), dtype=np.float64)
                bg_arr = np.asarray(selected_region.get("background_signature", []), dtype=np.float64)
                diff_arr = reg_arr - bg_arr if reg_arr.size == bg_arr.size else np.array([])

                st.markdown(f"""
- **Priority:** {selected_region['severity']} ({selected_region['contrast_ratio']:.1f}× baseline)
- **Location:** {selected_region['location_label']}
- **Area:** {selected_region['area']} px ({selected_region['area_percent']}%)
- **Mean / Max RX:** {float(selected_region['mean_score']):.2f} / {float(selected_region['max_score']):.2f}
                """)

                if diff_arr.size > 0:
                    top_bands = np.argsort(np.abs(diff_arr))[::-1][:3]
                    st.markdown("**Top Divergent Spectral Bands:**")
                    for b_idx in top_bands:
                        delta = diff_arr[b_idx]
                        direction = "higher" if delta >= 0 else "lower"
                        st.markdown(f"- **Band {int(b_idx)}:** {delta:+.3f} ({direction} than field)")

# ============================================================================
# TAB 5: FIELD ZONES (K-MEANS SEGMENTATION)
# ============================================================================

elif st.session_state.active_tab == "segmentation":
    st.markdown("### Field Zone Grouping (K-Means)")
    st.caption("Groups all pixels across the entire scene into 4 distinct spectral surface zones without using labels.")

    if st.button("🎨 Run K-Means Segmentation", type="primary"):
        with st.spinner("Grouping field pixels by spectral similarity..."):
            is_demo = (st.session_state.active_source == "demo")
            k_res, k_err = run_backend_analysis(
                algorithm="kmeans",
                is_demo=is_demo,
                file_bytes=st.session_state.uploaded_file_bytes,
                file_name=st.session_state.uploaded_file_name,
                variable_name=None if is_demo else st.session_state.selected_variable_name,
            )
            if k_err:
                st.error(k_err)
            else:
                st.session_state.kmeans_result = k_res
                st.success("Field zone segmentation complete.")

    if st.session_state.kmeans_result:
        n_clusters = int(st.session_state.kmeans_result.get("n_clusters", 4))
        col1, col2 = st.columns([1.4, 1])
        with col1:
            with st.container(border=True):
                st.markdown(f"#### Spectral Zone Map ({n_clusters} Cluster{'s' if n_clusters != 1 else ''})")
                if "cluster_map_image" in st.session_state.kmeans_result:
                    display_image(st.session_state.kmeans_result["cluster_map_image"])
                else:
                    st.error("Cluster map unavailable.")

        with col2:
            with st.container(border=True):
                st.markdown("#### Understanding Field Zones")
                st.markdown("""
- **Same color = similar spectrum:** Pixels sharing a color respond similarly across the hyperspectral bands (e.g., matching crop type, soil moisture, or ground cover).
- **Different from anomaly detection:** Anomalies highlight *rare outliers*, while segmentation maps the *main surface types* across the whole field.
- **Note:** Colors represent spectral similarity rather than pre-labeled crop species; pair with field knowledge or ground truth to name each zone.
                """)
    else:
        st.info("Click **Run K-Means Segmentation** above to partition the scene into 4 spectral zones.")

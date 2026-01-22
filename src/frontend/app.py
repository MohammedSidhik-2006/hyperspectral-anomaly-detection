import streamlit as st
import requests
import base64
from io import BytesIO
from PIL import Image

st.set_page_config(
    page_title="Hyperspectral Anomaly Detection",
    layout="centered",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
body {
    background-color: #0b1117;
}
[data-testid="stHeader"] {
    background: none;
}
h1, .st-bw, .st-c7, .st-c6 {
    color: black !important;
}
.stButton>button {
    border-radius: 25px;
    padding: 0.5em 2em;
    color: #fff;
    background: #2d77fa;
    border: none;
    font-size: 1em;
    transition: background 0.2s;
}
.stButton>button:hover {
    background: #174c8f;
}
hr {
    margin: 2em 0 !important;
    border-color: #252e36;
    border-width: 1.5px;
}
/* Better image captions */
.stImage > div {
    border: 2px solid #e0e0e0;
    border-radius: 8px;
    padding: 5px;
    background: white;
}
/* Info boxes */
.stAlert {
    border-radius: 8px;
}
</style>
""", unsafe_allow_html=True)

st.title("🔬 Hyperspectral Anomaly Detection")
st.caption("Upload hyperspectral files or normal images. Choose your detection algorithm and view results instantly.")

# Algorithm explanation in expander
with st.expander("ℹ️ About the Algorithms", expanded=False):
    st.markdown("""
    **K-Means Clustering**
    - Segments the image into 4 distinct groups based on spectral similarity
    - Best for: Images with clear, distinct material types
    - Output: Color-coded segmentation map (each color = one cluster)
    
    **RX (Reed-Xiaoli) Detector**
    - Statistical method that finds pixels that differ from the background
    - Best for: Detecting rare or unusual objects/materials
    - Output: Heat map showing anomaly scores (red = high anomaly, dark = normal)
    - Adjustable threshold: Lower % = only strongest anomalies, Higher % = more sensitive
    """)

uploaded_file = st.file_uploader("Upload image or hyperspectral `.mat` file", type=["png","jpg","jpeg","tiff","mat"], label_visibility='collapsed')

st.markdown("### Detection Method")
algorithm = st.radio(
    "Choose algorithm:",
    ["K-Means Clustering", "RX (Reed-Xiaoli) Detector"],
    horizontal=True,
    index=1,
    help="K-Means: Segments into groups | RX: Finds statistical outliers"
)

threshold = None
if "RX" in algorithm:
    threshold = st.slider(
        "Sensitivity (% of pixels to highlight as anomalies):",
        1, 20, value=5, step=1,
        help="Lower = only strongest anomalies | Higher = more sensitive detection"
    )

if uploaded_file is not None:
    st.markdown("---")
    st.markdown(f"📁 **File**: `{uploaded_file.name}` | **Size**: `{uploaded_file.size/1024:.1f} KB`")
    
    with st.expander("👁️ View Original Image", expanded=True):
        st.image(uploaded_file, use_container_width=True)
    
    st.markdown("---")
    
    if st.button("🚀 Start Detection", type="primary", use_container_width=True):
        with st.spinner("🔍 Analyzing image... This may take 10-30 seconds..."):
            files = {"file": (uploaded_file.name, uploaded_file, uploaded_file.type)}
            params = {"algorithm": "rx" if "RX" in algorithm else "kmeans"}
            if threshold: params["threshold"] = threshold
            
            try:
                r = requests.post("http://localhost:8000/upload-image/", files=files, params=params, timeout=180)
                if r.status_code == 200:
                    result = r.json()
                    false_color = base64.b64decode(result['false_color_image'])
                    anomaly_map = base64.b64decode(result['anomaly_map_image'])
                    
                    st.success("✅ Analysis Complete!")
                    st.markdown("---")
                    st.markdown("### 📊 Results")
                    
                    # Results in columns with clear explanations
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.markdown("#### 🎨 False Color Composite")
                        st.caption("Enhanced visualization using selected spectral bands")
                        st.image(false_color, use_container_width=True)
                        st.download_button(
                            "⬇️ Download False Color",
                            false_color,
                            file_name="false_color.png",
                            mime="image/png",
                            use_container_width=True
                        )
                    
                    with col2:
                        if "RX" in algorithm:
                            st.markdown("#### 🔥 Anomaly Heat Map")
                            st.caption(f"Red/bright areas = anomalies | Threshold: {threshold}%")
                        else:
                            st.markdown("#### 🎯 Segmentation Map")
                            st.caption("Each color represents a different cluster/group")
                        
                        st.image(anomaly_map, use_container_width=True)
                        st.download_button(
                            "⬇️ Download Anomaly Map",
                            anomaly_map,
                            file_name=f"anomaly_{params['algorithm']}.png",
                            mime="image/png",
                            use_container_width=True
                        )
                    
                    # Overlay for regular images
                    img_exts = ["png","jpg","jpeg","tiff"]
                    ext = uploaded_file.name.split(".")[-1].lower()
                    if ext in img_exts:
                        st.markdown("---")
                        st.markdown("#### 🔀 Overlay Visualization")
                        st.caption("Original image blended with anomaly detection results")
                        
                        orig = Image.open(uploaded_file).convert("RGBA")
                        res_overlay = Image.open(BytesIO(anomaly_map)).resize(orig.size).convert("RGBA")
                        overlay = Image.blend(orig, res_overlay, alpha=0.4)
                        st.image(overlay, use_container_width=True)
                        
                        overlay_buf = BytesIO()
                        overlay.save(overlay_buf, format='PNG')
                        st.download_button(
                            "⬇️ Download Overlay",
                            overlay_buf.getvalue(),
                            file_name="anomaly_overlay.png",
                            mime="image/png",
                            use_container_width=True
                        )
                    
                    # Summary info
                    st.markdown("---")
                    st.info(f"""
                    **Detection Summary:**
                    - Algorithm: {algorithm}
                    - Image Size: {result['shape'][0]}×{result['shape'][1]} pixels
                    {f"- Threshold: {threshold}% (top anomalies highlighted)" if threshold else "- Clusters: 4 groups identified"}
                    """)
                    
                else:
                    st.error("❌ Processing failed. Please try a different image.")
            except requests.exceptions.Timeout:
                st.error("⏱️ Request timed out. The image might be too large. Try a smaller file.")
            except requests.exceptions.ConnectionError:
                st.error("🔌 Cannot connect to backend. Make sure the backend server is running on port 8000.")
            except Exception as ex:
                st.error(f"❌ Error: {str(ex)}")
else:
    st.info("👆 Upload an image or .mat file above to get started!")

st.markdown("<hr/><small style='color:#868e96;'>Project by Batch-11 [2025]</small>", unsafe_allow_html=True)

import numpy as np

try:
    import cv2
    OPENCV_AVAILABLE = True
except ImportError:
    OPENCV_AVAILABLE = False

def clean_anomaly_mask(binary_mask):
    """
    Applies morphological opening and closing to remove noise.
    Returns the refined binary mask.
    """
    if not OPENCV_AVAILABLE:
        # Fallback if cv2 not available: return as is
        return np.asarray(binary_mask, dtype=np.uint8)
        
    # Ensure binary_mask is uint8
    mask_uint8 = np.asarray(binary_mask * 255, dtype=np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    
    # Opening removes small noise
    opened = cv2.morphologyEx(mask_uint8, cv2.MORPH_OPEN, kernel)
    # Closing fills small holes
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
    
    return np.asarray(closed > 0, dtype=np.uint8)

def _describe_location(cx, cy, width, height):
    """Return a human-friendly quadrant/position label for (cx, cy) inside (width, height)."""
    nx = cx / max(width, 1)
    ny = cy / max(height, 1)

    if ny < 0.33:
        v_pos = "North (Top)"
    elif ny > 0.67:
        v_pos = "South (Bottom)"
    else:
        v_pos = "Middle"

    if nx < 0.33:
        h_pos = "West (Left)"
    elif nx > 0.67:
        h_pos = "East (Right)"
    else:
        h_pos = "Center"

    if v_pos == "Middle" and h_pos == "Center":
        return "Center"
    if v_pos == "Middle":
        return h_pos
    if h_pos == "Center":
        return v_pos
    return f"{v_pos.split()[0]}-{h_pos.split()[0]}"


def _classify_severity(max_score, baseline_score):
    """Classify anomaly severity relative to scene baseline RX score."""
    ratio = max_score / max(baseline_score, 1e-6)
    if ratio >= 6.0:
        return "High"
    if ratio >= 2.8:
        return "Moderate"
    return "Low"


def extract_candidate_regions(refined_mask, rx_scores, min_area=5):
    """
    Uses connected components to extract regions, sorted by peak anomaly score
    so #1 is always the highest-priority anomaly.
    Returns a list of dictionaries with region stats and human-friendly metadata.
    """
    regions = []
    if not OPENCV_AVAILABLE:
        return regions
    
    try:
        # Ensure refined_mask is uint8
        mask_uint8 = np.asarray(refined_mask * 255, dtype=np.uint8)
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask_uint8, connectivity=8)
        img_h, img_w = refined_mask.shape[:2]
        total_pixels = max(img_h * img_w, 1)
        baseline_score = float(np.median(rx_scores)) if rx_scores.size > 0 else 1.0
        
        # Label 0 is background; collect surviving regions first, then sort by priority
        raw_regions = []
        for i in range(1, num_labels):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area >= min_area:
                x = int(stats[i, cv2.CC_STAT_LEFT])
                y = int(stats[i, cv2.CC_STAT_TOP])
                w = int(stats[i, cv2.CC_STAT_WIDTH])
                h = int(stats[i, cv2.CC_STAT_HEIGHT])
                
                # Extract rx_scores for this specific region
                region_mask = (labels == i)
                region_scores = rx_scores[region_mask]
                
                mean_score = float(np.mean(region_scores)) if len(region_scores) > 0 else 0.0
                max_score = float(np.max(region_scores)) if len(region_scores) > 0 else 0.0
                cx = float(centroids[i][0])
                cy = float(centroids[i][1])
                
                raw_regions.append({
                    "area": area,
                    "area_percent": round(100.0 * area / total_pixels, 2),
                    "bbox": [x, y, w, h],
                    "centroid": [cx, cy],
                    "mean_score": mean_score,
                    "max_score": max_score,
                    "severity": _classify_severity(max_score, baseline_score),
                    "contrast_ratio": round(max_score / max(baseline_score, 1e-6), 2),
                    "location_label": _describe_location(cx, cy, img_w, img_h),
                    "mask_coords": np.argwhere(region_mask).tolist()  # Store coordinates instead of full mask
                })

        # Sort highest anomaly intensity first so #1 is always the top priority zone
        raw_regions.sort(key=lambda r: (r["max_score"], r["area"]), reverse=True)
        for idx, r in enumerate(raw_regions, start=1):
            r["id"] = idx
            regions.append(r)
    except Exception as e:
        print(f"Error extracting regions: {e}")
        return regions
            
    return regions

def extract_region_spectral_signature(cube, region_mask_coords):
    """
    Extracts the mean spectral signature of the region and the background.
    region_mask_coords: list of [row, col] coordinates for the region
    """
    try:
        h, w, b = cube.shape
        region_mask_bool = np.zeros((h, w), dtype=bool)

        if region_mask_coords:
            coords = np.asarray(region_mask_coords, dtype=np.intp)
            valid = (coords[:, 0] >= 0) & (coords[:, 0] < h) & (coords[:, 1] >= 0) & (coords[:, 1] < w)
            coords = coords[valid]
            if len(coords) > 0:
                region_mask_bool[coords[:, 0], coords[:, 1]] = True
            
        background_mask = ~region_mask_bool
        
        # Calculate mean across bands for the region
        region_pixels = cube[region_mask_bool]
        if len(region_pixels) > 0:
            region_sig = np.mean(region_pixels, axis=0).tolist()
        else:
            region_sig = [0.0] * b
            
        # Calculate mean across bands for the background
        bg_pixels = cube[background_mask]
        if len(bg_pixels) > 0:
            bg_sig = np.mean(bg_pixels, axis=0).tolist()
        else:
            bg_sig = [0.0] * b
            
        return {
            "region_signature": region_sig,
            "background_signature": bg_sig
        }
    except Exception as e:
        print(f"Error extracting spectral signature: {e}")
        # Return default signatures on error
        b = cube.shape[2] if len(cube.shape) > 2 else 1
        return {
            "region_signature": [0.0] * b,
            "background_signature": [0.0] * b
        }

def generate_bounding_box_overlay(false_color, regions):
    """
    Draws bounding boxes over the false color image.
    false_color is assumed to be a normalized float array [0,1], shape (H,W,3)
    """
    if not OPENCV_AVAILABLE:
        return np.asarray(false_color, dtype=np.float32)
    
    try:
        # Clamp to [0, 1] and convert to uint8 RGB for cv2 drawing
        clipped = np.clip(np.asarray(false_color, dtype=np.float32), 0.0, 1.0)
        overlay = np.ascontiguousarray((clipped * 255), dtype=np.uint8).copy()
        img_h, img_w = overlay.shape[:2]
        
        # Red bounding boxes (RGB channel order, matching matplotlib imshow)
        color = (255, 0, 0)
        
        for r in regions:
            try:
                x, y, w, h = int(r["bbox"][0]), int(r["bbox"][1]), int(r["bbox"][2]), int(r["bbox"][3])
                x1 = max(0, min(img_w - 1, x))
                y1 = max(0, min(img_h - 1, y))
                # cv2.rectangle uses inclusive endpoints, so subtract 1 from width/height
                x2 = max(x1, min(img_w - 1, x + w - 1))
                y2 = max(y1, min(img_h - 1, y + h - 1))
                cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 1)

                text = f"#{r['id']}"
                text_x = max(0, min(img_w - 22, x1))
                # Keep label inside image bounds when region touches the top edge
                if y1 >= 12:
                    text_y = y1 - 4
                elif y2 + 10 < img_h:
                    text_y = y2 + 10
                else:
                    text_y = min(img_h - 3, y1 + 10)
                cv2.putText(overlay, text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1)
            except Exception as e:
                print(f"Error drawing region {r.get('id', 'unknown')}: {e}")
                continue
            
        # Convert back to float [0,1]
        return overlay.astype(np.float32) / 255.0
    except Exception as e:
        print(f"Error generating bounding box overlay: {e}")
        return np.asarray(false_color, dtype=np.float32)


def _boxes_overlap(a, b):
    """Return True if rectangles (x1, y1, x2, y2) intersect."""
    return not (a[2] <= b[0] or a[0] >= b[2] or a[3] <= b[1] or a[1] >= b[3])


def generate_display_overlay(false_color, regions, target_size=640):
    """
    Generates an upscaled, crisp false-color overlay with severity-colored
    bounding boxes and collision-free pill labels for clear visual inspection.
    """
    if not OPENCV_AVAILABLE:
        return np.asarray(false_color, dtype=np.float32)

    try:
        clipped = np.clip(np.asarray(false_color, dtype=np.float32), 0.0, 1.0)
        base_u8 = np.ascontiguousarray((clipped * 255), dtype=np.uint8)
        src_h, src_w = base_u8.shape[:2]
        scale = max(1, int(round(target_size / max(src_h, src_w))))
        dst_w, dst_h = src_w * scale, src_h * scale

        overlay = cv2.resize(base_u8, (dst_w, dst_h), interpolation=cv2.INTER_NEAREST)

        severity_colors = {
            "High": (239, 48, 48),       # Vivid red
            "Moderate": (245, 158, 11),  # Amber
            "Low": (56, 189, 248),       # Sky cyan
        }

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.45
        thickness = 1
        pad_x, pad_y = 4, 3
        placed_labels = []

        # Draw all bounding boxes first so labels sit cleanly on top
        scaled_boxes = []
        for r in regions:
            x, y, w, h = [int(v) for v in r["bbox"]]
            x1 = max(0, min(dst_w - 1, x * scale))
            y1 = max(0, min(dst_h - 1, y * scale))
            x2 = max(x1 + 1, min(dst_w - 1, (x + w) * scale - 1))
            y2 = max(y1 + 1, min(dst_h - 1, (y + h) * scale - 1))
            color = severity_colors.get(r.get("severity", "High"), (239, 68, 68))
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
            scaled_boxes.append((r, x1, y1, x2, y2, color))

        for r, x1, y1, x2, y2, color in scaled_boxes:
            text = f"#{r['id']}"
            (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
            pill_w = tw + 2 * pad_x
            pill_h = th + baseline + 2 * pad_y

            # Candidate anchor top-left positions for the pill badge
            candidates = [
                (x1, y1 - pill_h - 2),
                (x1, y2 + 3),
                (x2 + 3, y1),
                (x1 - pill_w - 3, y1),
                (x1, y1 + 2),
            ]
            # Extra stacked offsets in case multiple regions cluster tightly
            for step in range(1, 6):
                dy = step * (pill_h + 2)
                candidates.extend([
                    (x1, y1 - pill_h - 2 - dy),
                    (x1, y2 + 3 + dy),
                    (x2 + 3, y1 + dy),
                ])

            chosen = None
            for cx, cy in candidates:
                cx_c = max(1, min(dst_w - pill_w - 1, cx))
                cy_c = max(1, min(dst_h - pill_h - 1, cy))
                rect = (cx_c, cy_c, cx_c + pill_w, cy_c + pill_h)
                if not any(_boxes_overlap(rect, prev) for prev in placed_labels):
                    chosen = rect
                    break

            if chosen is None:
                cx_c = max(1, min(dst_w - pill_w - 1, x1))
                cy_c = max(1, min(dst_h - pill_h - 1, y1 - pill_h - 2))
                chosen = (cx_c, cy_c, cx_c + pill_w, cy_c + pill_h)

            placed_labels.append(chosen)
            lx1, ly1, lx2, ly2 = chosen

            # Dark backing + colored border for crisp legibility on any background
            cv2.rectangle(overlay, (lx1, ly1), (lx2, ly2), (15, 23, 42), -1)
            cv2.rectangle(overlay, (lx1, ly1), (lx2, ly2), color, 1)
            text_org = (lx1 + pad_x, ly2 - pad_y - baseline + 1)
            cv2.putText(overlay, text, text_org, font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)

        return overlay.astype(np.float32) / 255.0
    except Exception as e:
        print(f"Error generating display overlay: {e}")
        return generate_bounding_box_overlay(false_color, regions)

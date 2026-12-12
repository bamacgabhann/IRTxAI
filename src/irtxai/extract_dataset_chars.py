import os
import json
import warnings
import xml.etree.ElementTree as ET
from glob import glob
from pathlib import Path
from tqdm import tqdm

import cv2
import numpy as np
import pandas as pd
from dotenv import load_dotenv

from irtxai.globals import DATASETS
from irtxai.utils import ensure_deterministic_id

load_dotenv()

DATA_DIR: Path = Path.cwd() / os.getenv("DATA_DIR", "data")
DATASETS_DIR: Path = Path.cwd() / os.getenv("DATASETS_DIR", "datasets")
DEFAULT_ANALYZE = [k for k in DATASETS.keys()]

warnings.filterwarnings("ignore")

# Exponential spatial decay constant (64 px = 2x YOLO P5 stride) for local crowding density
CROWDING_DECAY_LAMBDA_PX: float = 64.0

# Standard Ultralytics YOLO letterbox input size used during training & evaluation
YOLO_INPUT_IMGSZ: float = 800.0


def parse_segm_points(segm_element) -> np.ndarray:
    """Parses XML <point-x>x,y</point-x> elements into an (N, 2) numpy array of coordinates."""
    points = []
    for point_elem in segm_element:
        if point_elem.tag.startswith("point-") and point_elem.text:
            x_str, y_str = point_elem.text.split(",")
            points.append([int(float(x_str)), int(float(y_str))])
    return np.array(points, dtype=np.int32)


def parse_coco_segmentation(segmentation: list) -> np.ndarray | None:
    """
    Converts a COCO segmentation polygon list [[x1, y1, x2, y2, ...]] into an (N, 2) int32 array.
    If an object is split into multiple polygon parts, selects the largest contour part.
    """
    if not isinstance(segmentation, list) or len(segmentation) == 0:
        return None

    valid_polys = []
    for poly in segmentation:
        if isinstance(poly, list) and len(poly) >= 6:
            pts = np.array(poly, dtype=np.int32).reshape((-1, 2))
            valid_polys.append(pts)

    if not valid_polys:
        return None
    if len(valid_polys) == 1:
        return valid_polys[0]
    # Return the polygon with the largest contour area if multi-part
    return max(valid_polys, key=lambda p: cv2.contourArea(p))


def standardize_obb(rect) -> tuple[tuple[float, float], tuple[float, float], float]:
    """
    Standardizes OpenCV's cv2.minAreaRect output.
    Ensures Width is always the major axis (length) and Angle is in [0, 180).
    """
    (cx, cy), (w, h), angle = rect

    if w < h:
        w, h = h, w
        angle += 90.0

    if angle >= 180.0:
        angle -= 180.0
    elif angle < 0.0:
        angle += 180.0

    return (float(cx), float(cy)), (float(w), float(h)), float(angle)


def calculate_radiometrics(image: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    """Calculates mean intensity and variance for a given masked region."""
    if np.count_nonzero(mask) == 0:
        return np.nan, np.nan
    pixels = image[mask == 255]
    return float(np.mean(pixels)), float(np.var(pixels))


def calculate_scr(target_mean: float, bg_mean: float) -> float:
    """Calculates Signal-to-Clutter Ratio in dB: 20 * log10(Target_Mean / BG_Mean)."""
    if pd.isna(target_mean) or pd.isna(bg_mean) or bg_mean < 1e-6 or target_mean < 1e-6:
        return np.nan
    return float(20.0 * np.log10(target_mean / bg_mean))


def calculate_cfar_cnr(target_mean: float, bg_mean: float, bg_var: float) -> float:
    """
    Calculates CFAR-style Contrast-to-Noise Ratio: (mu_target - mu_bg) / sigma_bg.
    Captures how background sea-clutter speckle variance degrades ship detectability.
    """
    if pd.isna(target_mean) or pd.isna(bg_mean) or pd.isna(bg_var) or bg_var < 1e-6:
        return np.nan
    return float((target_mean - bg_mean) / np.sqrt(bg_var))


def _tuple_iou(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]) -> float:
    """Fast 2D IoU between two (xmin, ymin, xmax, ymax) tuples."""
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
    area_b = max(1e-6, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
    return float(inter / (area_a + area_b - inter + 1e-6))


def calculate_cv_and_enl(mean_val: float, var_val: float) -> tuple[float, float]:
    """
    Calculates multiplicative SAR speckle Coefficient of Variation (CV = sigma / mu)
    and Equivalent Number of Looks (ENL = mu^2 / sigma^2).
    Returns (np.nan, np.nan) if mean or variance is invalid/zero.
    """
    if pd.isna(mean_val) or pd.isna(var_val) or mean_val < 1e-6 or var_val < 1e-6:
        return np.nan, np.nan
    cv_val = float(np.sqrt(var_val) / (mean_val + 1e-6))
    enl_val = float((mean_val ** 2) / (var_val + 1e-6))
    return cv_val, enl_val


def calculate_sidelobe_cross_ratio(
    image: np.ndarray,
    bg_mask: np.ndarray,
    cx: float,
    cy: float,
    half_angle_deg: float = 15.0,
) -> float:
    """
    Quantifies range/azimuth '+' impulse-response sidelobe spillover by comparing mean
    backscatter intensity in the cardinal arms (+/- half_angle_deg of 0/90 deg) against
    the diagonal quadrants (+/- half_angle_deg of 45/135 deg) inside the annular background ring.
    Operates strictly on nonzero ring coordinates for O(N_ring) speed.
    """
    ys, xs = np.nonzero(bg_mask == 255)
    if len(ys) < 4:
        return np.nan

    dy = ys.astype(np.float64) - cy
    dx = xs.astype(np.float64) - cx
    # Fold absolute angles from [0, 180] into [0, 90] so 0 & 180 map to 0, 90 maps to 90, 45 & 135 map to 45
    ang_abs = np.abs(np.rad2deg(np.arctan2(dy, dx)))
    ang90 = np.minimum(ang_abs, 180.0 - ang_abs)

    cardinal_mask = (ang90 <= half_angle_deg) | (ang90 >= (90.0 - half_angle_deg))
    diag_mask = np.abs(ang90 - 45.0) <= half_angle_deg

    if not np.any(cardinal_mask) or not np.any(diag_mask):
        return np.nan

    ring_vals = image[ys, xs].astype(np.float64)
    cardinal_mean = float(np.mean(ring_vals[cardinal_mask]))
    diag_mean = float(np.mean(ring_vals[diag_mask]))
    if diag_mean < 1e-6:
        return np.nan
    return float(cardinal_mean / (diag_mean + 1e-6))


def compute_geometry_and_radiometrics(objects_data: list[dict], img_path: Path) -> list[dict]:
    """
    Shared per-image geometry, spatial crowding, wrap-around-safe orientation, and OpenCV SAR
    radiometrics engine used by both XML and COCO JSON extractors.
    Loads the grayscale SAR image once per image file and processes all ships in that image.
    """
    if not objects_data:
        return []

    image = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        warnings.warn(f"Image file '{img_path}' could not be read.")
        img_loaded = False
    else:
        img_loaded = True

    # Pre-calculate object centers, pixel bounding boxes, and major axis lengths BEFORE the loop
    # (so popping temporary keys inside the loop never affects cross-object crowding metrics).
    n_objs = len(objects_data)
    centers: list[tuple[float, float]] = []
    pixel_boxes: list[tuple[float, float, float, float]] = []
    major_lengths: list[float] = []

    for obj_dict in objects_data:
        cx = float(obj_dict.get("r_cx", 0.5 * (obj_dict["xmin"] + obj_dict["xmax"])))
        cy = float(obj_dict.get("r_cy", 0.5 * (obj_dict["ymin"] + obj_dict["ymax"])))
        centers.append((cx, cy))
        pixel_boxes.append((
            float(obj_dict["xmin"]),
            float(obj_dict["ymin"]),
            float(obj_dict["xmax"]),
            float(obj_dict["ymax"]),
        ))
        if "rotated_bbox_w" in obj_dict and "rotated_bbox_h" in obj_dict:
            major_lengths.append(float(max(obj_dict["rotated_bbox_w"], obj_dict["rotated_bbox_h"])))
        else:
            major_lengths.append(float(max(obj_dict["bbox_w"], obj_dict["bbox_h"])))

    for i, obj_dict in enumerate(objects_data):
        img_w = int(obj_dict["image_w"])
        img_h = int(obj_dict["image_h"])

        obj_dict["image_total_pixels"] = img_w * img_h
        obj_dict["bbox_area"] = float(obj_dict["bbox_w"] * obj_dict["bbox_h"])
        obj_dict["bbox_aspect"] = float(
            max(obj_dict["bbox_w"], obj_dict["bbox_h"])
            / (min(obj_dict["bbox_w"], obj_dict["bbox_h"]) + 1e-6)
        )

        # 1. Spatial Proximity & True Crowding Metrics across all targets in the image
        cx_i, cy_i = centers[i]
        box_i = pixel_boxes[i]
        len_i = major_lengths[i]
        radius_2l = max(32.0, 2.0 * len_i)

        distances = [
            float(np.hypot(cx_i - centers[j][0], cy_i - centers[j][1]))
            for j in range(n_objs)
            if i != j
        ]
        neighbor_ious = [
            _tuple_iou(box_i, pixel_boxes[j])
            for j in range(n_objs)
            if i != j
        ]

        obj_dict["image_target_count"] = int(n_objs)
        obj_dict["nearest_neighbor_px"] = min(distances) if distances else -1.0
        # Exponential distance-decay kernel crowding index: sum_{j != i} exp(-d_ij / 64 px)
        # Naturally 0.0 for isolated ships; scales smoothly with both proximity and neighbor count
        obj_dict["local_crowding_index"] = (
            float(sum(np.exp(-d / CROWDING_DECAY_LAMBDA_PX) for d in distances))
            if distances
            else 0.0
        )
        # Fixed-radius (2x P5 stride = 64 px) and scale-adaptive (max(32, 2L)) neighbor counts
        obj_dict["neighbors_within_64px"] = int(sum(1 for d in distances if d <= CROWDING_DECAY_LAMBDA_PX))
        obj_dict["neighbors_within_2L"] = int(sum(1 for d in distances if d <= radius_2l))
        # Direct bounding-box overlap occlusion metric (CrowdHuman style NMS-conflict severity)
        obj_dict["max_neighbor_iou"] = float(max(neighbor_ious)) if neighbor_ious else 0.0

        # 2. Distance to image edge
        obj_dict["dist_to_edge_px"] = float(
            min(
                obj_dict["xmin"],
                obj_dict["ymin"],
                img_w - obj_dict["xmax"],
                img_h - obj_dict["ymax"],
            )
        )

        # 3. Oriented Bounding Box (OBB) derived metrics & wrap-around-safe orientation
        if "rotated_bbox_w" in obj_dict and "rotated_bbox_h" in obj_dict:
            rw = float(obj_dict["rotated_bbox_w"])
            rh = float(obj_dict["rotated_bbox_h"])
            target_l = max(rw, rh)
            target_w = min(rw, rh)
            obj_dict["target_l"] = target_l
            obj_dict["target_w"] = target_w
            obj_dict["rotated_bbox_area"] = rw * rh
            obj_dict["rotated_bbox_aspect"] = target_l / (target_w + 1e-6)

        if "target_phi" in obj_dict and pd.notna(obj_dict["target_phi"]):
            rad = np.deg2rad(float(obj_dict["target_phi"]))
            # Wrap-around-safe diagonal obliqueness in [0, 1] (0 = 0/90/180 deg, 1 = 45/135 deg)
            obj_dict["obliqueness_sin2phi"] = float(abs(np.sin(2.0 * rad)))
            # Wrap-around-safe horizontal (+1) vs vertical (-1) alignment in [-1, +1]
            obj_dict["hv_alignment_cos2phi"] = float(np.cos(2.0 * rad))

        # 4. OpenCV Radiometrics (Standard BBox & Polygon Segmentation Mask)
        if img_loaded:
            bbox_mask = np.zeros((img_h, img_w), dtype=np.uint8)
            x1 = max(0, int(round(obj_dict["xmin"])))
            y1 = max(0, int(round(obj_dict["ymin"])))
            x2 = min(img_w, int(round(obj_dict["xmax"])))
            y2 = min(img_h, int(round(obj_dict["ymax"])))
            cv2.rectangle(bbox_mask, (x1, y1), (x2, y2), 255, -1)

            # Proportional Background Ring (Expand by 50% of w/h)
            pad_w = max(1, int(round(obj_dict["bbox_w"] * 0.5)))
            pad_h = max(1, int(round(obj_dict["bbox_h"] * 0.5)))
            bx1, by1 = max(0, x1 - pad_w), max(0, y1 - pad_h)
            bx2, by2 = min(img_w, x2 + pad_w), min(img_h, y2 + pad_h)

            bbox_bg_mask = np.zeros((img_h, img_w), dtype=np.uint8)
            cv2.rectangle(bbox_bg_mask, (bx1, by1), (bx2, by2), 255, -1)
            bbox_bg_mask = cv2.bitwise_xor(bbox_bg_mask, bbox_mask)

            b_mean, b_var = calculate_radiometrics(image, bbox_mask)
            bbg_mean, bbg_var = calculate_radiometrics(image, bbox_bg_mask)

            obj_dict["bbox_intensity"] = b_mean
            obj_dict["bbox_variance"] = b_var
            obj_dict["bbox_bg_intensity"] = bbg_mean
            obj_dict["bbox_bg_variance"] = bbg_var
            obj_dict["bbox_SCR"] = calculate_scr(b_mean, bbg_mean)
            obj_dict["bbox_CNR"] = calculate_cfar_cnr(b_mean, bbg_mean, bbg_var)

            # Pre-compute Ultralytics letterbox scaling factor (imgsz = 800)
            letterbox_scale = YOLO_INPUT_IMGSZ / float(max(img_w, img_h, 1))
            img_total_px = float(max(img_w * img_h, 1))

            # Initialize the 10 advanced SAR descriptors cleanly in case polygon is absent
            obj_dict["yolo_input_area"] = float(obj_dict["bbox_area"] * (letterbox_scale ** 2))
            obj_dict["rel_area_frac"] = float(obj_dict["bbox_area"] / img_total_px)
            obj_dict["bbox_fill_ratio"] = np.nan
            obj_dict["hull_solidity"] = np.nan
            bbg_cv, bbg_enl = calculate_cv_and_enl(bbg_mean, bbg_var)
            obj_dict["bg_cv"] = bbg_cv
            obj_dict["bg_enl"] = bbg_enl
            obj_dict["bg_p95_to_target_mean"] = np.nan
            b_cv, _ = calculate_cv_and_enl(b_mean, b_var)
            obj_dict["target_cv"] = b_cv
            obj_dict["target_peak_to_mean"] = np.nan
            obj_dict["sidelobe_cross_ratio"] = calculate_sidelobe_cross_ratio(
                image, bbox_bg_mask, cx_i, cy_i
            )

            # --- RADIOMETRICS: SEGMENTATION MASK ---
            seg_pts = obj_dict.get("seg_points", None)
            if seg_pts is not None and len(seg_pts) >= 3:
                seg_mask = np.zeros((img_h, img_w), dtype=np.uint8)
                cv2.fillPoly(seg_mask, [seg_pts], 255)  # ty: ignore[no-matching-overload]

                target_area = int(cv2.countNonZero(seg_mask))
                if target_area == 0 and "coco_area" in obj_dict:
                    target_area = int(round(obj_dict["coco_area"]))

                kernel_size = max(3, int(np.sqrt(max(target_area, 1)) * 0.2))
                if kernel_size % 2 == 0:
                    kernel_size += 1
                kernel = np.ones((kernel_size, kernel_size), np.uint8)

                # Dilate twice to create an annular background ring past SAR sidelobes
                dilated_mask = cv2.dilate(seg_mask, kernel, iterations=2)
                seg_bg_mask = cv2.bitwise_xor(dilated_mask, seg_mask)

                s_mean, s_var = calculate_radiometrics(image, seg_mask)
                sbg_mean, sbg_var = calculate_radiometrics(image, seg_bg_mask)

                obj_dict["seg_area"] = float(target_area)
                obj_dict["seg_intensity"] = s_mean
                obj_dict["seg_variance"] = s_var
                obj_dict["seg_bg_intensity"] = sbg_mean
                obj_dict["seg_bg_variance"] = sbg_var
                obj_dict["seg_SCR"] = calculate_scr(s_mean, sbg_mean)
                obj_dict["seg_CNR"] = calculate_cfar_cnr(s_mean, sbg_mean, sbg_var)

                bbox_xseg_mask = cv2.bitwise_xor(bbox_mask, seg_mask)
                bx_mean, bx_var = calculate_radiometrics(image, bbox_xseg_mask)
                obj_dict["bbox_xseg_intensity"] = bx_mean
                obj_dict["bbox_xseg_variance"] = bx_var
                obj_dict["bbox_seg_SCR"] = calculate_scr(s_mean, bx_mean)
                obj_dict["bbox_seg_CNR"] = calculate_cfar_cnr(s_mean, bx_mean, bx_var)

                # --- ADVANCED SAR DESCRIPTORS (TIER 1 & TIER 2) ---
                # 1. Letterbox-rescaled YOLO input area (800x800 FPN scale) & relative image area
                obj_dict["yolo_input_area"] = float(target_area * (letterbox_scale ** 2))
                obj_dict["rel_area_frac"] = float(target_area / img_total_px)

                # 2. Horizontal bounding-box foreground occupancy & rasterized convex-hull solidity
                obj_dict["bbox_fill_ratio"] = float(
                    np.clip(target_area / (obj_dict["bbox_area"] + 1e-6), 0.0, 1.0)
                )
                hull_pts = cv2.convexHull(seg_pts)
                hull_mask = np.zeros((img_h, img_w), dtype=np.uint8)
                cv2.fillPoly(hull_mask, [hull_pts], 255)  # ty: ignore[no-matching-overload]
                hull_px_area = int(cv2.countNonZero(hull_mask))
                obj_dict["hull_solidity"] = (
                    float(np.clip(target_area / float(hull_px_area), 0.0, 1.0))
                    if hull_px_area > 0
                    else np.nan
                )

                # 3. Scale-invariant multiplicative background speckle texture (CV & ENL)
                sbg_cv, sbg_enl = calculate_cv_and_enl(sbg_mean, sbg_var)
                obj_dict["bg_cv"] = sbg_cv
                obj_dict["bg_enl"] = sbg_enl

                # 4. OS-CFAR Peak Clutter Confuser Ratio: P95(annular bg) / mu(target)
                sbg_pixels = image[seg_bg_mask == 255]
                if len(sbg_pixels) > 0 and pd.notna(s_mean) and s_mean >= 1e-6:
                    bg_p95 = float(np.percentile(sbg_pixels, 95))
                    obj_dict["bg_p95_to_target_mean"] = float(bg_p95 / (s_mean + 1e-6))

                # 5. Internal Target Multi-Scatterer Fragmentation (CV & P95/Mean)
                seg_cv, _ = calculate_cv_and_enl(s_mean, s_var)
                obj_dict["target_cv"] = seg_cv
                seg_pixels = image[seg_mask == 255]
                if len(seg_pixels) > 0 and pd.notna(s_mean) and s_mean >= 1e-6:
                    target_p95 = float(np.percentile(seg_pixels, 95))
                    obj_dict["target_peak_to_mean"] = float(target_p95 / (s_mean + 1e-6))

                # 6. Cardinal vs. Diagonal Sidelobe Cross-Energy Ratio on the annular background ring
                obj_dict["sidelobe_cross_ratio"] = calculate_sidelobe_cross_ratio(
                    image, seg_bg_mask, cx_i, cy_i
                )

        # Remove all temporary placeholder keys so only final schema columns remain
        for temp_key in (
            "xmin",
            "ymin",
            "xmax",
            "ymax",
            "r_cx",
            "r_cy",
            "rotated_bbox_w",
            "rotated_bbox_h",
            "seg_points",
            "img_path",
            "coco_area",
            "truncated",
            "difficult",
        ):
            obj_dict.pop(temp_key, None)

    return objects_data


def extract_from_xml_dir(
    xml_dir: Path,
    analyze: str,
    img_dir: Path,
    split: str,
    location_type: str,
) -> list[dict]:
    """
    Extracts object dictionaries from a directory of Pascal VOC / XML files
    and runs `compute_geometry_and_radiometrics` on each image.
    """
    xml_files = sorted(glob(str(xml_dir / "*.xml")))
    fraction_records: list[dict] = []

    for xml_path in tqdm(xml_files, desc=f"[{analyze}] XML {split}/{location_type}", leave=False):
        tree = ET.parse(xml_path)
        root = tree.getroot()

        filename: str = root.find("filename").text  # ty: ignore[missing-union-attribute, invalid-assignment]
        img_path = img_dir / filename

        size_elem = root.find("size")
        img_w: int = int(size_elem.find("width").text)  # ty: ignore[missing-union-attribute, invalid-argument-type]
        img_h: int = int(size_elem.find("height").text)  # ty: ignore[missing-union-attribute, invalid-argument-type]

        objects_data: list[dict] = []
        for obj in root.findall("object"):
            obj_dict: dict = {
                "image_fname": filename,
                "dataset": analyze,
                "split": split,
                "location_type": location_type,
                "image_w": img_w,
                "image_h": img_h,
            }

            bndbox = obj.find("bndbox")
            xmin = float(bndbox.find("xmin").text)  # ty: ignore[missing-union-attribute, invalid-argument-type]
            ymin = float(bndbox.find("ymin").text)  # ty: ignore[missing-union-attribute, invalid-argument-type]
            xmax = float(bndbox.find("xmax").text)  # ty: ignore[missing-union-attribute, invalid-argument-type]
            ymax = float(bndbox.find("ymax").text)  # ty: ignore[missing-union-attribute, invalid-argument-type]
            bbox_w = float(bndbox.find("bbox_w").text) if bndbox.find("bbox_w") is not None else (xmax - xmin)  # ty: ignore[missing-union-attribute, invalid-argument-type]
            bbox_h = float(bndbox.find("bbox_h").text) if bndbox.find("bbox_h") is not None else (ymax - ymin)  # ty: ignore[missing-union-attribute, invalid-argument-type]

            obj_dict["xmin"] = xmin
            obj_dict["ymin"] = ymin
            obj_dict["xmax"] = xmax
            obj_dict["ymax"] = ymax
            obj_dict["bbox_w"] = bbox_w
            obj_dict["bbox_h"] = bbox_h

            obj_dict["norm_bbox"] = np.array(
                [xmin / img_w, ymin / img_h, xmax / img_w, ymax / img_h],
                dtype=np.float32,
            )
            obj_dict["label_bbox"] = f"[{xmin:.1f}, {ymin:.1f}, {xmax:.1f}, {ymax:.1f}]"

            r_bndbox = obj.find("rotated_bndbox")
            if r_bndbox is not None:
                obj_dict["r_cx"] = float(r_bndbox.find("rotated_bbox_cx").text)  # ty: ignore[missing-union-attribute, invalid-argument-type]
                obj_dict["r_cy"] = float(r_bndbox.find("rotated_bbox_cy").text)  # ty: ignore[missing-union-attribute, invalid-argument-type]
                obj_dict["rotated_bbox_w"] = float(r_bndbox.find("rotated_bbox_w").text)  # ty: ignore[missing-union-attribute, invalid-argument-type]
                obj_dict["rotated_bbox_h"] = float(r_bndbox.find("rotated_bbox_h").text)  # ty: ignore[missing-union-attribute, invalid-argument-type]
                obj_dict["target_phi"] = float(r_bndbox.find("rotated_bbox_theta").text)  # ty: ignore[missing-union-attribute, invalid-argument-type]

            segm = obj.find("segm")
            if segm is not None:
                obj_dict["seg_points"] = parse_segm_points(segm)

            objects_data.append(obj_dict)

        objects_data = compute_geometry_and_radiometrics(objects_data, img_path)
        fraction_records.extend(objects_data)

    return fraction_records


def _load_yolo_txt_boxes(label_path: Path, img_w: int, img_h: int) -> list[dict]:
    """
    Reads an Ultralytics YOLO .txt label file (class cx cy w h in normalized [0, 1] coords)
    and returns a list of bounding box dictionaries with pixel and normalized [xmin, ymin, xmax, ymax].
    """
    boxes: list[dict] = []
    if not label_path.is_file():
        return boxes

    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cx, cy, nw, nh = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
            n_xmin = cx - 0.5 * nw
            n_ymin = cy - 0.5 * nh
            n_xmax = cx + 0.5 * nw
            n_ymax = cy + 0.5 * nh

            xmin = n_xmin * img_w
            ymin = n_ymin * img_h
            xmax = n_xmax * img_w
            ymax = n_ymax * img_h

            boxes.append({
                "xmin": xmin,
                "ymin": ymin,
                "xmax": xmax,
                "ymax": ymax,
                "bbox_w": xmax - xmin,
                "bbox_h": ymax - ymin,
                "norm_bbox": np.array([n_xmin, n_ymin, n_xmax, n_ymax], dtype=np.float32),
            })
    return boxes


def _bbox_iou(box_a: dict, box_b: dict) -> float:
    """Computes 2D Intersection-over-Union (IoU) between two bbox dicts with xmin, ymin, xmax, ymax."""
    return _tuple_iou(
        (box_a["xmin"], box_a["ymin"], box_a["xmax"], box_a["ymax"]),
        (box_b["xmin"], box_b["ymin"], box_b["xmax"], box_b["ymax"]),
    )


def extract_from_json(
    json_annotations: dict,
    splits: dict,
    analyze: str,
    datasets_dir: Path,
    reconcile_with_yolo_labels: bool = True,
) -> list[dict]:
    """
    Extracts object dictionaries from COCO-format JSON files (e.g., HRSID),
    reconciling with YOLO .txt labels so row counts and deterministic IDs match 100%.
    """
    loc_images: dict[str, str] = {}
    df_anns: pd.DataFrame | None = None
    df_images: pd.DataFrame | None = None

    for loc, jsonfile in json_annotations.items():
        jsonpath = datasets_dir / jsonfile
        if not jsonpath.exists():
            warnings.warn(f"JSON file not found: {jsonpath}")
            continue

        with open(jsonpath, "r", encoding="utf-8") as f:
            json_data = json.load(f)

        if loc == "full_annotations":
            print(f"[{analyze}] Reading full annotations from {jsonpath}...")
            df_anns = pd.DataFrame(json_data["annotations"])
            df_images = pd.DataFrame(json_data["images"])
        else:
            for img in json_data.get("images", []):
                loc_images[img["file_name"]] = loc

    if df_anns is None or df_images is None:
        raise ValueError(f"Could not load 'full_annotations' for dataset '{analyze}'.")

    # Map image metadata onto annotations
    img_id_to_fname = df_images.set_index("id")["file_name"]
    img_id_to_w = df_images.set_index("id")["width"]
    img_id_to_h = df_images.set_index("id")["height"]

    df_anns["image_fname"] = df_anns["image_id"].map(img_id_to_fname)
    df_anns["image_w"] = df_anns["image_id"].map(img_id_to_w).astype(int)
    df_anns["image_h"] = df_anns["image_id"].map(img_id_to_h).astype(int)
    df_anns["location_type"] = df_anns["image_fname"].map(loc_images).fillna("unspecified")

    # Map each image filename to its dataset split ('train', 'validation', 'test'), image path, and YOLO .txt path
    split_images: dict[str, str] = {}
    fname_to_path: dict[str, Path] = {}
    fname_to_label_path: dict[str, Path] = {}
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    for split_name, fractions in splits.items():
        for _, frac_cfg in fractions.items():
            img_rel_dir = frac_cfg.get("images")
            lbl_rel_dir = frac_cfg.get("labels")
            if not img_rel_dir:
                continue
            img_dir = datasets_dir / img_rel_dir
            lbl_dir = (datasets_dir / lbl_rel_dir) if lbl_rel_dir else None
            if not img_dir.is_dir():
                continue
            for p in img_dir.iterdir():
                if p.is_file() and p.suffix.lower() in valid_exts:
                    split_images[p.name] = split_name
                    fname_to_path[p.name] = p
                    if lbl_dir is not None:
                        lbl_candidate = lbl_dir / f"{p.stem}.txt"
                        if lbl_candidate.is_file():
                            fname_to_label_path[p.name] = lbl_candidate

    df_anns["split"] = df_anns["image_fname"].map(split_images).fillna("unspecified")

    # Group annotations by image_fname and also check any images that only have .txt labels (e.g. P0036_...)
    anns_by_fname: dict[str, pd.DataFrame] = {
        str(k): grp for k, grp in df_anns.groupby("image_fname", sort=False, dropna=False)
    }
    all_image_fnames = list(df_images["file_name"].astype(str).unique())
    img_meta_w = dict(zip(df_images["file_name"].astype(str), df_images["width"].astype(int)))
    img_meta_h = dict(zip(df_images["file_name"].astype(str), df_images["height"].astype(int)))

    all_records: list[dict] = []
    n_txt_fallback_added = 0
    n_json_unmatched_dropped = 0

    for image_fname in tqdm(all_image_fnames, desc=f"[{analyze}] Processing images & masks"):
        img_path = fname_to_path.get(image_fname)
        if img_path is None:
            img_path = datasets_dir / analyze / "images" / image_fname

        img_w = int(img_meta_w.get(image_fname, 800))
        img_h = int(img_meta_h.get(image_fname, 800))
        split_val = str(split_images.get(image_fname, "unspecified"))
        loc_val = str(loc_images.get(image_fname, "unspecified"))

        group = anns_by_fname.get(image_fname, None)
        json_objs: list[dict] = []

        if group is not None:
            for _, ann in group.iterrows():
                x, y, w, h = ann["bbox"]
                xmin, ymin = float(x), float(y)
                bbox_w, bbox_h = float(w), float(h)
                xmax, ymax = xmin + bbox_w, ymin + bbox_h

                obj_dict: dict = {
                    "image_fname": image_fname,
                    "dataset": analyze,
                    "split": split_val,
                    "location_type": loc_val,
                    "image_w": img_w,
                    "image_h": img_h,
                    "xmin": xmin,
                    "ymin": ymin,
                    "xmax": xmax,
                    "ymax": ymax,
                    "bbox_w": bbox_w,
                    "bbox_h": bbox_h,
                    "norm_bbox": np.array(
                        [xmin / img_w, ymin / img_h, xmax / img_w, ymax / img_h],
                        dtype=np.float32,
                    ),
                    "label_bbox": f"[{xmin:.1f}, {ymin:.1f}, {xmax:.1f}, {ymax:.1f}]",
                    "coco_area": float(ann.get("area", w * h)),
                }

                seg_pts = parse_coco_segmentation(ann.get("segmentation", []))
                if seg_pts is not None:
                    obj_dict["seg_points"] = seg_pts
                    rect = cv2.minAreaRect(seg_pts)
                    (cx, cy), (rot_w, rot_h), phi = standardize_obb(rect)
                    obj_dict["r_cx"] = cx
                    obj_dict["r_cy"] = cy
                    obj_dict["rotated_bbox_w"] = rot_w
                    obj_dict["rotated_bbox_h"] = rot_h
                    obj_dict["target_phi"] = phi

                json_objs.append(obj_dict)

        # Reconcile with the image's YOLO .txt label file if available
        lbl_path = fname_to_label_path.get(image_fname)
        if reconcile_with_yolo_labels and lbl_path is not None:
            txt_boxes = _load_yolo_txt_boxes(lbl_path, img_w, img_h)
            used_json_indices: set[int] = set()
            reconciled_objs: list[dict] = []

            for t_box in txt_boxes:
                best_j = -1
                best_iou = 0.1
                for j_idx, j_obj in enumerate(json_objs):
                    if j_idx in used_json_indices:
                        continue
                    iou = _bbox_iou(t_box, j_obj)
                    if iou > best_iou:
                        best_iou = iou
                        best_j = j_idx

                if best_j >= 0:
                    used_json_indices.add(best_j)
                    matched_obj = json_objs[best_j].copy()
                    # Lock norm_bbox to the .txt coordinates so spatial sorting in generate_deterministic_id is identical
                    matched_obj["norm_bbox"] = t_box["norm_bbox"]
                    reconciled_objs.append(matched_obj)
                else:
                    # Edge-truncated target present in .txt labels & ground_truths_hrsid.feather, but omitted in full_annotations.json
                    n_txt_fallback_added += 1
                    x1_i = max(0, int(round(t_box["xmin"])))
                    y1_i = max(0, int(round(t_box["ymin"])))
                    x2_i = min(img_w, max(x1_i + 1, int(round(t_box["xmax"]))))
                    y2_i = min(img_h, max(y1_i + 1, int(round(t_box["ymax"]))))
                    box_pts = np.array([[x1_i, y1_i], [x2_i, y1_i], [x2_i, y2_i], [x1_i, y2_i]], dtype=np.int32)
                    rect = cv2.minAreaRect(box_pts)
                    (cx, cy), (rot_w, rot_h), phi = standardize_obb(rect)

                    fallback_obj: dict = {
                        "image_fname": image_fname,
                        "dataset": analyze,
                        "split": split_val,
                        "location_type": loc_val,
                        "image_w": img_w,
                        "image_h": img_h,
                        "xmin": t_box["xmin"],
                        "ymin": t_box["ymin"],
                        "xmax": t_box["xmax"],
                        "ymax": t_box["ymax"],
                        "bbox_w": t_box["bbox_w"],
                        "bbox_h": t_box["bbox_h"],
                        "norm_bbox": t_box["norm_bbox"],
                        "label_bbox": f"[{t_box['xmin']:.1f}, {t_box['ymin']:.1f}, {t_box['xmax']:.1f}, {t_box['ymax']:.1f}]",
                        "coco_area": float(t_box["bbox_w"] * t_box["bbox_h"]),
                        "seg_points": box_pts,
                        "r_cx": cx,
                        "r_cy": cy,
                        "rotated_bbox_w": rot_w,
                        "rotated_bbox_h": rot_h,
                        "target_phi": phi,
                    }
                    reconciled_objs.append(fallback_obj)

            n_json_unmatched_dropped += len(json_objs) - len(used_json_indices)
            objects_data = reconciled_objs
        else:
            objects_data = json_objs

        if objects_data:
            objects_data = compute_geometry_and_radiometrics(objects_data, img_path)
            all_records.extend(objects_data)

    if reconcile_with_yolo_labels and fname_to_label_path:
        print(
            f"[{analyze}] Reconciled JSON with YOLO .txt labels: "
            f"added {n_txt_fallback_added} edge-truncated .txt targets, "
            f"excluded {n_json_unmatched_dropped} JSON-only targets -> {len(all_records)} total targets."
        )

    return all_records


def diagnose_row_discrepancies(df_new: pd.DataFrame, reference_feather: str | Path) -> None:
    """Compares a newly extracted DataFrame against an existing reference .feather file."""
    ref_path = Path(reference_feather)
    if not ref_path.is_file():
        return

    df_ref = pd.read_feather(ref_path)
    fname_col = "image_fname" if "image_fname" in df_ref.columns else ("image_path" if "image_path" in df_ref.columns else None)
    if fname_col is None:
        return

    df_new_reset = df_new.reset_index() if df_new.index.name == "id" else df_new.copy()

    if "image_fname" not in df_new_reset.columns:
        if "image_path" in df_new_reset.columns:
            df_new_reset["image_fname"] = df_new_reset["image_path"]
    print(
        f"[Row Check] Comparing new extraction ({len(df_new_reset)} rows) "
        f"vs. '{ref_path.name}' ({len(df_ref)} rows)..."
    )
    if len(df_new_reset) == len(df_ref):
        print(f"[Row Check] Exact match: both have {len(df_new_reset)} rows!")
    else:
        counts_new = df_new_reset.groupby("image_fname").size()
        counts_ref = df_ref.groupby(fname_col).size()
        comp = pd.DataFrame({"ref_count": counts_ref, "new_count": counts_new}).fillna(0).astype(int)
        diff_imgs = comp[comp["ref_count"] != comp["new_count"]]
        print(
            f"[Row Check] Found {len(diff_imgs)} images with differing target counts "
            f"(total delta = {int((comp['ref_count'] - comp['new_count']).sum())} rows):"
        )
        print(diff_imgs.head(20).to_string())


def extract_dataset_characteristics(
    data: dict = DATASETS,
    analyze: str = DEFAULT_ANALYZE[0],
    datasets_dir: str | Path | None = None,
    deduplicate_bboxes: bool = False,
    reference_feather: str | Path | None = None,
) -> pd.DataFrame:
    """
    Extracts physical characteristics for a specified dataset from XML annotations (e.g., SSDD)
    or COCO JSON annotations (e.g., HRSID) and grayscale SAR images.
    Saves output feather file to DATA_DIR / f"{analyze}_chars.feather".

    :param data: dict, Dictionary containing details of datasets from globals.py
    :param analyze: str, Name of dataset to run analysis on (e.g. 'SSDD' or 'HRSID')
    :param datasets_dir: str|Path|None, Base datasets directory
    :param deduplicate_bboxes: bool, Default False. Keep False so annotations sharing identical
                               bounding box coordinates are not dropped and row counts match
                               the ground-truth confidence matrix.
    :param reference_feather: str|Path|None, Optional path to an existing .feather file (e.g.,
                              ground-truth confidence feather) to verify exact row-count alignment.
    """
    if datasets_dir is None:
        datasets_dir = DATASETS_DIR
    else:
        datasets_dir = Path(datasets_dir)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []

    dataset_cfg = data.get(analyze, {})
    json_annotations = dataset_cfg.get("json_annotations", None)
    splits = dataset_cfg.get("splits", {})

    # Path A: COCO JSON dataset (e.g., HRSID)
    if json_annotations:
        records.extend(
            extract_from_json(
                json_annotations=json_annotations,
                splits=splits,
                analyze=analyze,
                datasets_dir=datasets_dir,
            )
        )

    # Path B: XML directory dataset
    for split_name, fractions in splits.items():
        for location_type, frac_cfg in fractions.items():
            xml_rel = frac_cfg.get("xml_annotations") or frac_cfg.get("full_annotations")
            img_rel = frac_cfg.get("images")
            if xml_rel and img_rel:
                xml_dir = datasets_dir / xml_rel
                img_dir = datasets_dir / img_rel
                if xml_dir.is_dir():
                    records.extend(
                        extract_from_xml_dir(
                            xml_dir=xml_dir,
                            analyze=analyze,
                            img_dir=img_dir,
                            split=split_name,
                            location_type=location_type,
                        )
                    )

    if not records:
        raise RuntimeError(
            f"No object records were extracted for dataset '{analyze}'. "
            f"Verify that '{datasets_dir}' contains the dataset files."
        )

    df_chars = pd.DataFrame(records)

    # Optional bounding-box deduplication
    if deduplicate_bboxes:
        df_chars["temp_hash_key"] = df_chars["norm_bbox"].apply(lambda x: str(np.round(x, 6).tolist()))
        before_len = len(df_chars)
        df_chars = (
            df_chars.drop_duplicates(subset=["image_fname", "temp_hash_key"], keep="last")
            .reset_index(drop=True)
            .drop(columns=["temp_hash_key"])
        )
        print(f"[{analyze}] Deduplicated {before_len - len(df_chars)} identical bboxes ({len(df_chars)} remaining).")

    # Add deterministic unique ID for objects (sorted by image_fname, nxmin, nymin)
    df_chars = ensure_deterministic_id(df_chars, analyze)

    if reference_feather is not None:
        diagnose_row_discrepancies(df_chars, reference_feather)

    out_feather = DATA_DIR / f"{analyze}_chars.feather"

    df_out = df_chars.reset_index(drop=False)
    df_out.to_feather(out_feather)

    print(
        f"[{analyze}] Extracted {len(df_out)} targets across "
        f"{df_out['image_fname'].nunique()} images.\n"
        f"  -> Columns ({len(df_out.columns)}): {list(df_out.columns)}\n"
        f"  -> Saved to: {out_feather}"
    )
    return df_chars


if __name__ == "__main__":
    for dataset in DATASETS.keys():
        extract_dataset_characteristics(analyze=dataset)

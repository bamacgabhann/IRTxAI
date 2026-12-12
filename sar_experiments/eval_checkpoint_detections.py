import os
import gc
import argparse

# Prevent CUDA allocator fragmentation across 500+ sequential checkpoints
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import numpy as np
import pandas as pd
from ultralytics import YOLO
from pathlib import Path
from tqdm import tqdm

from irtxai.globals import DATASETS, ARCHITECTURES, DEFAULT_NANO_ARCHS
from dotenv import load_dotenv

load_dotenv()

OUTPUT_DIR: Path = Path.cwd() / os.getenv("OUTPUT_DIR", "OUTPUT")
DATA_DIR: Path = Path.cwd() / os.getenv("DATA_DIR", "data")
RUNS_DIR: Path = Path.cwd() / os.getenv("RUNS_DIR", "runs")
DATASETS_DIR: Path = Path.cwd() / os.getenv("DATASETS_DIR", "datasets")

PROJ = 'sarship'
IOU_THRESHOLD = 0.5
NMS_IOU_THRESHOLD = 0.70   # Matches Ultralytics val.py default NMS IoU threshold (0.70)
FP_MIN_CONF = 0.10         # Minimum confidence to log an unmatched background False Positive


def compute_iou_matrix(gt_boxes: np.ndarray, pred_boxes: np.ndarray) -> np.ndarray:
    """
    Vectorized pairwise IoU between N ground-truth boxes (N, 4) and M predicted boxes (M, 4)
    in [x1, y1, x2, y2] format. Returns (N, M) float array.
    """
    if len(gt_boxes) == 0 or len(pred_boxes) == 0:
        return np.zeros((len(gt_boxes), len(pred_boxes)), dtype=np.float64)

    ix1 = np.maximum(gt_boxes[:, None, 0], pred_boxes[None, :, 0])
    iy1 = np.maximum(gt_boxes[:, None, 1], pred_boxes[None, :, 1])
    ix2 = np.minimum(gt_boxes[:, None, 2], pred_boxes[None, :, 2])
    iy2 = np.minimum(gt_boxes[:, None, 3], pred_boxes[None, :, 3])

    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_gt = np.maximum(0.0, gt_boxes[:, 2] - gt_boxes[:, 0]) * np.maximum(0.0, gt_boxes[:, 3] - gt_boxes[:, 1])
    area_pred = np.maximum(0.0, pred_boxes[:, 2] - pred_boxes[:, 0]) * np.maximum(0.0, pred_boxes[:, 3] - pred_boxes[:, 1])

    return inter / (area_gt[:, None] + area_pred[None, :] - inter + 1e-9)


def match_ultralytics_style(
    img_gts: list[dict],
    predictions: list[dict],
    iou_thresh: float = IOU_THRESHOLD,
    fp_min_conf: float = FP_MIN_CONF,
) -> tuple[list[float], list[dict]]:
    """
    Matches predictions to ground-truth targets using the exact greedy highest-confidence-first
    assignment rule of Ultralytics `BaseValidator.match_predictions()`:
      1. Predictions are sorted strictly in descending order of confidence (`conf`).
      2. Each prediction (starting from highest confidence) is matched to the available
         unmatched ground-truth box with the highest IoU >= `iou_thresh`.
      3. Secondary/redundant boxes overlapping an ALREADY-MATCHED ground-truth box
         (IoU >= `iou_thresh`) are suppressed as duplicate proposals on a true target
         rather than being misclassified as background False Positives!
      4. Only predictions that do NOT overlap any ground-truth box at `IoU >= iou_thresh`
         (and have `conf >= fp_min_conf`) are recorded as genuine False Positives.
    """
    n_gt = len(img_gts)
    matched_confs = [0.0] * n_gt

    if not predictions:
        return matched_confs, []

    # Sort predictions strictly by confidence descending (Ultralytics standard)
    sorted_preds = sorted(predictions, key=lambda p: p["conf"], reverse=True)
    pred_boxes = np.array([p["box"] for p in sorted_preds], dtype=np.float64)

    if n_gt == 0:
        # Background-only image: all confident predictions are genuine False Positives
        fps = [p for p in sorted_preds if p["conf"] >= fp_min_conf]
        return matched_confs, fps

    gt_boxes = np.array([gt["norm_bbox"] for gt in img_gts], dtype=np.float64)
    iou_mat = compute_iou_matrix(gt_boxes, pred_boxes)  # shape (n_gt, n_pred)

    gt_claimed = np.zeros(n_gt, dtype=bool)
    false_positives: list[dict] = []

    for p_idx, pred in enumerate(sorted_preds):
        ious_for_pred = iou_mat[:, p_idx]
        max_any_gt_iou = float(np.max(ious_for_pred))

        # Check unclaimed ground truths first
        unclaimed_ious = np.where(~gt_claimed, ious_for_pred, -1.0)
        best_gt_idx = int(np.argmax(unclaimed_ious))
        best_unclaimed_iou = float(unclaimed_ious[best_gt_idx])

        if best_unclaimed_iou >= iou_thresh:
            # True Positive: highest-confidence prediction claiming this GT box
            gt_claimed[best_gt_idx] = True
            matched_confs[best_gt_idx] = float(pred["conf"])
        elif max_any_gt_iou >= iou_thresh:
            # Secondary/duplicate box overlapping an already-matched GT ship:
            # Suppress so it is NEVER counted as a background False Positive
            continue
        else:
            # Genuine False Positive on background/clutter
            if pred["conf"] >= fp_min_conf:
                false_positives.append(pred)

    return matched_confs, false_positives


def get_checkpoint_paths(
    architecture: str,
    trained_on: str,
    proj: str = PROJ,
    epochs: int = 500,
    checkpoint_dir: Path | None = None,
) -> dict[str, Path]:
    """
    Returns an ordered dictionary mapping '{architecture.lower()}_{trained_on}_epoch{epoch}'
    to its existing .pt checkpoint path.
    """
    checkpoint_paths: dict[str, Path] = {}
    base_dir = (
        checkpoint_dir
        if checkpoint_dir is not None
        else (RUNS_DIR / "detect" / proj / f"{architecture}_{trained_on}" / "weights")
    )
    for epoch in range(epochs):
        checkpoint_name = f"{architecture.lower()}_{trained_on}_epoch{epoch}"
        checkpoint_path = base_dir / f"epoch{epoch}.pt"
        if checkpoint_path.is_file():
            checkpoint_paths[checkpoint_name] = checkpoint_path
    return checkpoint_paths


def run_granular_evaluation(
    archs: list[str] | None,
    trained_on: str,
    test_on: str,
    proj: str = PROJ,
    gt_feather: Path | None = None,
    fp_dir: Path | None = None,
    batch_size: int = 16,
    flush_every_n_epochs: int = 50,
    imgsz: int = 800,
):
    """
    Runs Ultralytics-consistent inference across all images in `test_on` for every saved
    checkpoint of each architecture in `archs`, recording:
      - Exact confidence-priority True Positive confidences in `gt_feather`
      - Genuine background False Positives in `fp_dir / '{m_name}_fp.feather'`

    Uses explicit Python-side mini-batch chunking so Ultralytics never loads the entire
    image list into a single GPU tensor batch.
    """
    if archs is None:
        archs = [a for a in ARCHITECTURES.keys()]

    if gt_feather is None:
        gt_feather = DATA_DIR / f"ground_truths_{trained_on.lower()}.feather"
    if fp_dir is None:
        fp_dir = DATA_DIR / f"{trained_on}_FP"
    fp_dir.mkdir(parents=True, exist_ok=True)
    gt_feather.parent.mkdir(parents=True, exist_ok=True)

    # 1. Index all images and ground-truth labels across splits
    image_paths: dict[str, Path] = {}
    gts_by_image: dict[str, list[dict]] = {}
    splits = DATASETS.get(test_on, {}).get("splits", {})
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    for split_name, fractions in splits.items():
        for location_type, frac_cfg in fractions.items():
            img_dir = DATASETS_DIR / frac_cfg["images"]
            label_dir = DATASETS_DIR / frac_cfg["labels"]
            if not img_dir.is_dir():
                continue
            for img_p in sorted(img_dir.iterdir()):
                if not img_p.is_file() or img_p.suffix.lower() not in valid_exts:
                    continue
                img_name = img_p.name
                # Guard against datasets like SSDD where multiple location_type entries
                # ('inshore' and 'offshore') point to the exact same test images/labels directory.
                if img_name in image_paths:
                    continue
                image_paths[img_name] = img_p
                gts_by_image[img_name] = []

                label_path = label_dir / f"{img_p.stem}.txt"
                if label_path.is_file():
                    with open(label_path, "r", encoding="utf-8") as f:
                        for line in f:
                            parts = line.strip().split()
                            if len(parts) >= 5:
                                _, x, y, w, h = map(float, parts[:5])
                                gts_by_image[img_name].append({
                                    "image_fname": img_name,
                                    "split": split_name,
                                    "location_type": location_type,
                                    "norm_bbox": [x - 0.5 * w, y - 0.5 * h, x + 0.5 * w, y + 0.5 * h],
                                })

    all_image_names = sorted(image_paths.keys())
    all_image_list = [image_paths[name] for name in all_image_names]

    # Build master Ground-Truth table (or load existing to resume)
    if gt_feather.is_file():
        df_gt = pd.read_feather(gt_feather)
        # Re-link row indices per image_fname for O(1) column assignment
        row_indices_by_image: dict[str, list[int]] = {}
        for idx, fn in enumerate(df_gt["image_fname"]):
            row_indices_by_image.setdefault(str(fn), []).append(idx)
    else:
        flat_gts: list[dict] = []
        row_indices_by_image = {}
        for img_name in all_image_names:
            for gt in gts_by_image[img_name]:
                row_indices_by_image.setdefault(img_name, []).append(len(flat_gts))
                flat_gts.append(gt.copy())
        df_gt = pd.DataFrame(flat_gts)

    # 2. Evaluate each architecture and checkpoint
    for arch in (archprog := tqdm(archs, desc="Evaluating architectures")):
        archprog.set_description(f"Architecture: {arch} trained on {trained_on}")
        model_paths = get_checkpoint_paths(architecture=arch, trained_on=trained_on, proj=proj, epochs=500)
        if not model_paths:
            continue

        # Pre-allocate all epoch columns for this architecture in memory
        new_cols = [m for m in model_paths.keys() if m not in df_gt.columns]
        if new_cols:
            zero_block = pd.DataFrame(0.0, index=df_gt.index, columns=new_cols, dtype=np.float32)
            df_gt = pd.concat([df_gt, zero_block], axis=1)

        epochs_since_flush = 0
        for m_name, model_path in (cpt_prog := tqdm(model_paths.items(), desc="Checkpoints", leave=False)):
            fp_feather = fp_dir / f"{m_name}_fp.feather"
            # Skip if FP file already exists (written only after GT confs are populated;
            # handles Epoch 0 checkpoints that legitimately produce 0.0 TP detections cleanly)
            if fp_feather.is_file() and m_name in df_gt.columns:
                continue

            cpt_prog.set_description(f"{m_name}")
            model = YOLO(model_path)
            col_confs = np.zeros(len(df_gt), dtype=np.float32)
            fp_records: list[dict] = []

            predict_kwargs: dict = {
                "device": 0,
                "conf": 0.001,
                "iou": NMS_IOU_THRESHOLD,
                "stream": False,
                "verbose": False,
            }
            if imgsz is not None:
                predict_kwargs["imgsz"] = imgsz

            # Explicitly slice into mini-batches so Ultralytics never batches all images at once
            with torch.inference_mode():
                for start_idx in range(0, len(all_image_list), batch_size):
                    chunk_names = all_image_names[start_idx : start_idx + batch_size]
                    chunk_paths = [str(p) for p in all_image_list[start_idx : start_idx + batch_size]]

                    results = model.predict(
                        source=chunk_paths,
                        batch=len(chunk_paths),
                        **predict_kwargs,
                    )

                    for img_name, result in zip(chunk_names, results):
                        predictions: list[dict] = []
                        if result.boxes is not None and len(result.boxes) > 0:
                            boxes = result.boxes.xyxyn.cpu().numpy()
                            confs = result.boxes.conf.cpu().numpy()
                            for box, conf in zip(boxes, confs):
                                predictions.append({"box": box.tolist(), "conf": float(conf)})

                        img_gts = gts_by_image.get(img_name, [])
                        matched_confs, img_fps = match_ultralytics_style(img_gts, predictions)

                        gt_row_idxs = row_indices_by_image.get(img_name, [])
                        for r_idx, c_val in zip(gt_row_idxs, matched_confs):
                            col_confs[r_idx] = c_val

                        for fp in img_fps:
                            fp_records.append({
                                "image_fname": img_name,
                                "fp_bbox": fp["box"],
                                m_name: float(fp["conf"]),
                            })

                    del results

            df_gt[m_name] = col_confs

            # Always write FP file (even if empty, so resume logic knows this epoch completed cleanly)
            if fp_records:
                pd.DataFrame(fp_records).to_feather(fp_feather)
            else:
                pd.DataFrame(columns=["image_fname", "fp_bbox", m_name]).to_feather(fp_feather)

            epochs_since_flush += 1
            if epochs_since_flush >= flush_every_n_epochs:
                df_gt.to_feather(gt_feather)
                epochs_since_flush = 0

            # Clear Ultralytics' cached predictor reference to prevent slow VRAM creep across epochs
            if hasattr(model, "predictor"):
                model.predictor = None
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        df_gt.to_feather(gt_feather)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Systematic detection evaluation")
    parser.add_argument("--IRT", action="store_true", help="IRT-weighted nano/tiny model evaluation.")
    args = parser.parse_args()

    if args.IRT:
        for ds in DATASETS.keys():
            run_granular_evaluation(
                archs=DEFAULT_NANO_ARCHS,
                trained_on=f"{ds}_IRT",
                test_on=ds,
                proj="sarship-irt",
                gt_feather=DATA_DIR / f"ground_truths_irt_{ds.lower()}.feather",
                fp_dir=DATA_DIR / f"{ds}_IRT_FP",
                imgsz=800,
            )

    else:
        for ds in DATASETS.keys():
            run_granular_evaluation(
                archs=[a for a in ARCHITECTURES.keys()],
                trained_on=ds,
                test_on=ds,
                proj="sarship",
                gt_feather=DATA_DIR / f"{ds.lower()}_ground_truths.feather",
                fp_dir=DATA_DIR / f"{ds}_FP",
                imgsz=800,
            )

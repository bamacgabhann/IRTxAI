import os
import re
import warnings
from pathlib import Path
from typing import Any, Literal
from tqdm import tqdm

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from numpy.typing import NDArray

from irtxai.globals import ARCHITECTURES, DATASETS
from irtxai.utils import load_with_id

load_dotenv()

OUTPUT_DIR: Path = Path.cwd() / os.getenv("OUTPUT_DIR", "OUTPUT")
DATA_DIR: Path = Path.cwd() / os.getenv("DATA_DIR", "data")
DEFAULT_ANALYZE = [k for k in DATASETS.keys()]

warnings.filterwarnings('ignore')


def get_fp_sums_per_epoch(
    model_name: str,
    fp_dir: Path,
    max_epoch: int = 499,
    analyze: str = DEFAULT_ANALYZE[0],
    valid_test_fnames: set[str] | None = None
) -> NDArray[np.float64]:
    """
    Computes the sum of False Positive detection confidences for each epoch of a given architecture.
    If valid_test_fnames is provided, restricts FP sums strictly to the unseen test set images
    so that late-epoch memorization of the training split does not distort the baseline.
    """
    fp_sums: NDArray[np.float64] = np.zeros(max_epoch + 1, dtype=np.float64)

    for epoch in range(max_epoch + 1):
        fp_file: Path = fp_dir / f"{model_name.lower()}_{analyze}_epoch{epoch}_fp.feather"
        if not os.path.exists(fp_file):
            fp_sums[epoch] = 0.0
            continue

        df_fp: pd.DataFrame = pd.read_feather(fp_file)
        if valid_test_fnames is not None and 'image_fname' in df_fp.columns:
            df_fp = df_fp[df_fp['image_fname'].isin(valid_test_fnames)]

        conf_cols = [c for c in df_fp.columns if c not in ['image_fname', 'fp_bbox']]
        if conf_cols and len(df_fp) > 0:
            fp_sums[epoch] = float(df_fp[conf_cols[0]].sum())

    return fp_sums


def calculate_epistemic_discount_vector(
    model_name: str,
    fp_dir: Path | None = None,
    max_epoch: int = 499,
    late_start: int = 450,
    analyze: str = DEFAULT_ANALYZE[0],
    tp_sums: NDArray[np.float64] | None = None,
    valid_test_fnames: set[str] | None = None,
    method: Literal['soft_precision', 'fp_ratio'] = 'soft_precision'
) -> NDArray[np.float64]:
    """
    Calculates the alpha(t) discount vector for an architecture across epochs.
    Supports two methods:
      - 'soft_precision': Calibrates using the Signal-to-Total confidence ratio
        TP_Energy(t) / (TP_Energy(t) + FP_Energy(t)), preventing unfair penalties on
        peak-mAP checkpoints whose TP and FP energies scale together, while penalizing
        early epochs that output low TP energy and high relative FP clutter.
      - 'fp_ratio': Original ratio of FP_Energy(t) / Late_Stage_FP_Energy.
    """
    if fp_dir is None:
        fp_dir: Path = DATA_DIR / f"{analyze}_FP"

    fp_sums = get_fp_sums_per_epoch(
        model_name=model_name,
        fp_dir=fp_dir,
        max_epoch=max_epoch,
        analyze=analyze,
        valid_test_fnames=valid_test_fnames
    )

    if method == 'soft_precision' and tp_sums is not None:
        soft_prec = tp_sums / (tp_sums + fp_sums + 1e-6)
        baseline_prec = float(np.maximum(np.mean(soft_prec[late_start:]), 1e-6))
        alpha_vector = np.clip(soft_prec / baseline_prec, 0.0, 1.0)
        return alpha_vector

    # Fallback 'fp_ratio' method
    late_stage_energy: np.floating[Any] = np.maximum(np.mean(fp_sums[late_start:]), 1e-6)
    ratios: NDArray[np.float64] = fp_sums / late_stage_energy
    
    # Calculate alpha(t). If Ratio < 1 (fewer FPs than late stage), cap alpha at 1.0 (no penalty)
    # No reward for having zero FPs by artificially inflating True Positives!
    alpha_vector: NDArray[np.float64] = np.where(ratios > 1.0, 1.0 / ratios, 1.0)
    
    return alpha_vector # returned directly after assignment for readability

def apply_epistemic_discount(
    conf_file: str | Path,
    floor: bool = False,
    analyze: str = DEFAULT_ANALYZE[0],
    fp_dir: Path | None = None,
    out_path: Path | None = None,
    archs: list | None = None,
    max_epoch: int = 499,
    late_start: int = 450,
    method: Literal['logit_sdt', 'soft_precision', 'fp_ratio'] = 'logit_sdt',
    sdt_gamma: float = 1.0
):
    """
    Applies the Epistemic Discount to the True Positive confidence matrix.
    :param conf_file: str|Path, file containing raw confidence data to be adjusted.
    :param floor: bool, if True, applies a monotonic future minimum floor.
    :param analyze: str, name of dataset being analyzed.
    :param fp_dir: Path, optional, directory containing False Positive confidence files.
    :param out_path: Path, optional, output feather file path.
    :param archs: list, optional, list of architectures to analyze.
    :param max_epoch: int, maximum epoch index (default 499 for 500 epochs).
    :param late_start: int, epoch index from which the converged baseline is measured.
    :param method:
        - 'logit_sdt' (Recommended): Subtracts excess Clutter-to-Signal log-ratio in pre-sigmoid
          logit space (Signal Detection Theory d' adjustment), avoiding the radial straight-line
          collinearity caused by multiplying saturated probabilities by a common scalar.
        - 'soft_precision': Probability-space discount using SoftPrecision(t) / SoftPrecision_late.
        - 'fp_ratio': Original probability-space discount using Late_FP / FP(t).
    :param sdt_gamma: float, scaling weight for the logit-space clutter threshold shift.
    """
    df_conf: pd.DataFrame = load_with_id(conf_file, analyze=analyze)

    if fp_dir is None:
        fp_dir: Path = DATA_DIR / f"{analyze}_FP"

    if out_path is None:
        out_path: Path = (p := Path(conf_file)).with_stem(f"{p.stem}_discount_{method}")

    if archs is None:
        archs: list = [a for a in ARCHITECTURES.keys()]

    pattern = re.compile(rf"^(yolo[a-zA-Z0-9]+)_{analyze}_epoch(\d+)$", re.IGNORECASE)
    meta_cols = [col for col in df_conf.columns if not pattern.match(col)]

    # Identify test-split image filenames if split metadata is available
    valid_test_fnames: set[str] | None = None
    test_row_mask: NDArray[np.bool_] | None = None
    if 'split' in df_conf.columns:
        test_row_mask = (df_conf['split'].str.lower() == 'test').to_numpy()
        if 'image_fname' in df_conf.columns and np.any(test_row_mask):
            valid_test_fnames = set(df_conf.loc[test_row_mask, 'image_fname'].unique())

    adjusted_blocks: list[pd.DataFrame] = [df_conf[meta_cols].copy()]

    for architecture in (archprog := tqdm(archs, desc=f"Calculating epistemic discounts ({method})")):
        tqdm.set_description(archprog, desc=f"Calculating epistemic discounts ({method}): {architecture}", refresh=True)
        model_cols: list[str] = [f"{architecture.lower()}_{analyze}_epoch{e}" for e in range(max_epoch + 1)]
        
        # Verify all columns exist, fill missing with 0.0
        available_cols: list[str] = [c for c in model_cols if c in df_conf.columns]
        if len(available_cols) == 0:
            continue
        if len(available_cols) < (max_epoch + 1):
            warnings.warn(f"Available columns for {architecture}: {len(available_cols)}")

        raw_matrix = df_conf[available_cols].fillna(0.0).to_numpy(dtype=np.float64)
        epoch_indices = [int(c.split('epoch')[-1]) for c in available_cols]

        # Compute TP confidence sums (strictly on test rows if available)
        if test_row_mask is not None and np.any(test_row_mask):
            tp_sums_full = np.zeros(max_epoch + 1, dtype=np.float64)
            tp_sums_full[epoch_indices] = np.sum(raw_matrix[test_row_mask, :], axis=0)
        else:
            tp_sums_full = np.zeros(max_epoch + 1, dtype=np.float64)
            tp_sums_full[epoch_indices] = np.sum(raw_matrix, axis=0)

        if method == 'logit_sdt':
            fp_sums_full = get_fp_sums_per_epoch(
                model_name=architecture,
                fp_dir=fp_dir,
                max_epoch=max_epoch,
                analyze=analyze,
                valid_test_fnames=valid_test_fnames
            )
            # Clutter-to-Signal Ratio CSR(t) = FP_Energy(t) / (TP_Energy(t) + eps)
            csr_full = fp_sums_full / (tp_sums_full + 1.0)
            csr_late = float(np.maximum(np.mean(csr_full[late_start:]), 1e-4))
            csr_ratio = np.maximum(1.0, csr_full[epoch_indices] / csr_late)

            # Subtract clutter penalty in logit space: z_adj = logit(P_raw) - gamma * ln(csr_ratio)
            eps = 1e-5
            clipped_raw = np.clip(raw_matrix, eps, 1.0 - eps)
            logits_raw = np.log(clipped_raw / (1.0 - clipped_raw))
            logit_shift = sdt_gamma * np.log(csr_ratio)[None, :]
            logits_adj = logits_raw - logit_shift
            discounted_matrix = 1.0 / (1.0 + np.exp(-np.clip(logits_adj, -100.0, 100.0)))
            # Preserve exact zeros where raw detection was 0.0
            discounted_matrix = np.where(raw_matrix <= eps, 0.0, discounted_matrix)

        else:
            alpha_vector = calculate_epistemic_discount_vector(
                model_name=architecture,
                fp_dir=fp_dir,
                max_epoch=max_epoch,
                late_start=late_start,
                analyze=analyze,
                tp_sums=tp_sums_full,
                valid_test_fnames=valid_test_fnames,
                method=method
            )
            if len(available_cols) < (max_epoch + 1):
                alpha_vector = alpha_vector[epoch_indices]
            discounted_matrix = raw_matrix * alpha_vector[None, :]

        if floor:
            # Calculate the Future Minimum Floor using reverse cumulative minimum
            # np.minimum.accumulate running backwards across the epoch axis (axis=1)
            # e.g., [0.9, 0.4, 0.6] -> reverse -> [0.6, 0.4, 0.9] -> cummin -> [0.6, 0.4, 0.4] -> reverse -> [0.4, 0.4, 0.6]
            floor_matrix = np.minimum.accumulate(raw_matrix[:, ::-1], axis=1)[:, ::-1]

            # Final Adjustment: max(Discounted, Floor)
            adjusted_matrix = np.maximum(discounted_matrix, floor_matrix)
        else:
            adjusted_matrix = discounted_matrix

        # Append as a single contiguous DataFrame block to avoid memory fragmentation
        block_df = pd.DataFrame(adjusted_matrix, index=df_conf.index, columns=available_cols)
        adjusted_blocks.append(block_df)

    df_adjusted = pd.concat(adjusted_blocks, axis=1)
    df_adjusted.reset_index(drop=False).to_feather(out_path)


if __name__ == "__main__":
    for dataset in DATASETS.keys():
        CONF_FILE = DATA_DIR / f"{dataset.lower()}_ground_truths.feather"
        apply_epistemic_discount(CONF_FILE, analyze=dataset, floor=False, method='logit_sdt')

    # After IRT-weighted training:
    # for dataset in DEFAULT_ANALYZE:
    #     CONF_FILE = DATA_DIR / f"ground_truths_irt_{dataset.lower()}.feather"
    #     apply_epistemic_discount(CONF_FILE, analyze=f"{dataset}_IRT", floor=False, method='logit_sdt')
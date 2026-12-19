"""Out-of-Fold Image-Grouped Empirical Precision Calibration (PAVA) for ``irtxai``.

Solves cross-paradigm confidence-manifold mismatch before Continuous IRT and
Multidimensional IRT (e.g., aligning Softmax Two-Stage R-CNNs, Sigmoid BCE/VFL YOLOs,
Focal One-Stage FCOS/RetinaNet, and Hungarian-Query DETR/ViT Transformers onto a single
shared empirical probability scale).

Mathematical Formulation:
    For each detector :math:`m`, we estimate a strictly monotone non-decreasing mapping
    :math:`\\hat{f}_m: [0, 1] \\to [0, 1]` via Pool-Adjacent-Violators (Isotonic Regression)
    over binned True Positive and open-set False Positive detections:

    .. math::
        \\tilde{P}_{i,m} = \\hat{f}_m^{(-k(i))}(s_{i,m})
        \\approx \\mathbb{P}\\!\\left(\\mathrm{TP} \\mid \\text{raw score} = s_{i,m}\\right)

    where :math:`k(i) \\in \\{0, \\dots, K-1\\}` is a deterministic image-level fold so no
    target ever calibrates itself (zero leakage), within-model rank ordering on positive
    detections is preserved, and exact zero-confidence misses remain strictly ``0.0``.

Storage Footprint:
    Requires only a compact ``(n_folds, n_bins)`` integer/float FP histogram per detector
    (``5 x 200 x 8 bytes = 8 KB`` uncompressed, ``~1.6 KB`` compressed in ``.npz``) logged
    during inference across all non-crowd unmatched detections down to the TP score floor.

Compatible with Python >= 3.10.
"""

from __future__ import annotations

import zlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.isotonic import IsotonicRegression


@dataclass
class CalibrationConfig:
    """Configuration for Out-of-Fold Image-Grouped Empirical Precision Calibration."""

    n_bins: int = 200
    n_folds: int = 5
    min_score_eps: float = 1e-5
    y_min: float = 0.0
    y_max: float = 1.0
    preserve_exact_zeros: bool = True
    anchor_zero_weight: float = 1e-3

    def __post_init__(self) -> None:
        if self.n_bins < 10:
            raise ValueError(f"n_bins must be >= 10, got {self.n_bins}.")
        if self.n_folds < 2:
            raise ValueError(f"n_folds must be >= 2 for out-of-fold calibration, got {self.n_folds}.")
        if not (0.0 <= self.y_min < self.y_max <= 1.0):
            raise ValueError(f"Expected 0 <= y_min < y_max <= 1, got ({self.y_min}, {self.y_max}).")


@dataclass
class CalibrationResult:
    """Typed container returned by :func:`calibrate_empirical_precision`."""

    calibrated_responses: pd.DataFrame
    summary: pd.DataFrame
    curves: dict[str, pd.DataFrame]
    config: CalibrationConfig
    metadata: dict[str, Any] = field(default_factory=dict)

    def save(self, out_dir: str | Path) -> Path:
        """Saves calibrated responses, summary table, and per-model reliability curves."""
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        resp_p = d / "calibrated_responses.feather"
        self.calibrated_responses.reset_index().to_feather(resp_p)
        self.summary.to_csv(d / "calibration_summary.csv", index=False)

        if self.curves:
            frames = []
            for m_id, df_c in self.curves.items():
                tmp = df_c.copy()
                tmp.insert(0, "subject_id", str(m_id))
                frames.append(tmp)
            pd.concat(frames, ignore_index=True).to_csv(d / "calibration_reliability_curves.csv", index=False)
        return resp_p


# =============================================================================
# DETERMINISTIC IMAGE-FOLD & 200-BIN FP HISTOGRAM UTILITIES
# =============================================================================
def build_score_bin_edges(n_bins: int = 200) -> np.ndarray:
    """Returns equal-width histogram bin edges spanning ``[0.0, 1.0]``."""
    return np.linspace(0.0, 1.0, int(n_bins) + 1, dtype=np.float64)


def image_id_to_fold(image_id: Any, n_folds: int = 5) -> int:
    """Deterministic, process-independent fold assignment in ``0 .. n_folds - 1`` via CRC32."""
    raw_bytes = str(image_id).encode("utf-8")
    return int(zlib.crc32(raw_bytes) % int(n_folds))


def assign_deterministic_image_folds(
    image_ids: Sequence[Any] | pd.Series | np.ndarray,
    n_folds: int = 5,
) -> np.ndarray:
    """Maps a sequence of image IDs / filenames to deterministic fold indices ``0 .. n_folds - 1``."""
    return np.fromiter(
        (image_id_to_fold(iid, n_folds=n_folds) for iid in image_ids),
        dtype=np.int32,
        count=len(image_ids),
    )


def accumulate_scores_into_fold_histogram(
    scores: np.ndarray | Sequence[float],
    fold_idx: int,
    hist_2d: np.ndarray,
    bin_edges: np.ndarray,
    *,
    min_score_eps: float = 1e-5,
) -> None:
    """Accumulates raw detection scores into row ``fold_idx`` of a ``(n_folds, n_bins)`` histogram."""
    arr = np.asarray(scores, dtype=np.float64)
    if arr.size == 0:
        return
    arr = arr[np.isfinite(arr) & (arr > min_score_eps)]
    if arr.size == 0:
        return
    arr = np.clip(arr, 0.0, 1.0)
    counts, _ = np.histogram(arr, bins=bin_edges)
    hist_2d[int(fold_idx)] += counts


def save_fp_histograms_npz(
    path: str | Path,
    fp_hists_by_model: dict[str, np.ndarray],
    *,
    n_bins: int = 200,
    n_folds: int = 5,
    extra_meta: dict[str, Any] | None = None,
) -> Path:
    """Persists per-model ``(n_folds, n_bins)`` FP score histograms into a compact ``.npz`` archive."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "__n_bins__": np.array([int(n_bins)], dtype=np.int32),
        "__n_folds__": np.array([int(n_folds)], dtype=np.int32),
        "__model_ids__": np.array(list(fp_hists_by_model.keys()), dtype=object),
    }
    if extra_meta:
        for k, v in extra_meta.items():
            payload[f"__meta_{k}__"] = np.array([v], dtype=object)
    for m_id, hist in fp_hists_by_model.items():
        payload[f"fp::{m_id}"] = np.asarray(hist, dtype=np.float64)
    np.savez_compressed(p, **payload)
    return p


def load_fp_histograms_npz(path: str | Path) -> tuple[dict[str, np.ndarray], int, int]:
    """Loads per-model FP histograms from ``.npz`` created by :func:`save_fp_histograms_npz`."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"FP histogram archive not found: {p}")
    data = np.load(p, allow_pickle=True)
    n_bins = int(data["__n_bins__"][0])
    n_folds = int(data["__n_folds__"][0])
    out: dict[str, np.ndarray] = {}
    for key in data.files:
        if key.startswith("fp::"):
            m_id = key[4:]
            out[m_id] = np.asarray(data[key], dtype=np.float64)
    return out, n_bins, n_folds


# =============================================================================
# CORE ISOTONIC (PAVA) EMPIRICAL PRECISION CALIBRATION ENGINE
# =============================================================================
def fit_isotonic_precision_calibrator(
    tp_counts: np.ndarray,
    fp_counts: np.ndarray,
    bin_edges: np.ndarray,
    *,
    y_min: float = 0.0,
    y_max: float = 1.0,
    anchor_zero_weight: float = 1e-3,
) -> tuple[IsotonicRegression, pd.DataFrame]:
    """Fits a monotone non-decreasing Isotonic (PAVA) calibrator mapping raw score -> ``P(TP | score)``.

    Args:
        tp_counts: 1D array of True Positive counts per score bin (length ``n_bins``).
        fp_counts: 1D array of open-set False Positive counts per score bin (length ``n_bins``).
        bin_edges: 1D array of bin edges of length ``n_bins + 1``.
        y_min: Minimum calibrated probability (default ``0.0``).
        y_max: Maximum calibrated probability (default ``1.0``).
        anchor_zero_weight: Tiny weight at ``x = 0.0, y = 0.0`` so scores below the lowest
            observed bin interpolate smoothly down to zero instead of clamping upward.

    Returns:
        Tuple ``(fitted_calibrator, curve_df)`` where ``curve_df`` tabulates bin centers,
        TP/FP counts, raw empirical precision, and smoothed isotonic precision.
    """
    tp = np.maximum(np.asarray(tp_counts, dtype=np.float64), 0.0)
    fp = np.maximum(np.asarray(fp_counts, dtype=np.float64), 0.0)
    totals = tp + fp
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    active = totals > 0.0
    if not np.any(active):
        iso = IsotonicRegression(y_min=y_min, y_max=y_max, increasing=True, out_of_bounds="clip")
        iso.fit(np.array([0.0, 1.0]), np.array([0.0, 1.0]))
        curve_df = pd.DataFrame({
            "bin_center": centers,
            "n_tp": tp,
            "n_fp": fp,
            "n_total": totals,
            "empirical_precision": np.nan,
            "isotonic_precision": centers,
        })
        return iso, curve_df

    x_act = centers[active]
    y_act = tp[active] / totals[active]
    w_act = totals[active]

    if anchor_zero_weight > 0.0 and float(x_act[0]) > 0.0:
        x_fit = np.concatenate([[0.0], x_act])
        y_fit = np.concatenate([[0.0], y_act])
        w_fit = np.concatenate([[float(anchor_zero_weight)], w_act])
    else:
        x_fit, y_fit, w_fit = x_act, y_act, w_act

    iso = IsotonicRegression(y_min=y_min, y_max=y_max, increasing=True, out_of_bounds="clip")
    iso.fit(x_fit, y_fit, sample_weight=w_fit)

    emp_prec = np.where(active, tp / np.maximum(totals, 1.0), np.nan)
    iso_prec = np.asarray(iso.predict(centers), dtype=np.float64)
    curve_df = pd.DataFrame({
        "bin_center": centers,
        "n_tp": tp,
        "n_fp": fp,
        "n_total": totals,
        "empirical_precision": emp_prec,
        "isotonic_precision": iso_prec,
    })
    return iso, curve_df


def calibrate_empirical_precision(
    responses_df: pd.DataFrame,
    fp_histograms: dict[str, np.ndarray],
    *,
    image_ids: Sequence[Any] | pd.Series | np.ndarray | None = None,
    fold_ids: np.ndarray | None = None,
    config: CalibrationConfig | None = None,
    missing_fp_policy: str = "raise",
) -> CalibrationResult:
    """Applies Out-of-Fold Image-Grouped Empirical Precision Calibration to a wide response matrix.

    Args:
        responses_df: Wide DataFrame ``(n_items x n_models)`` of raw matched detection
            confidences in ``[0, 1]`` (``0.0`` for missed targets).
        fp_histograms: Mapping ``model_id -> fp_hist`` where ``fp_hist`` has shape
            ``(n_folds, n_bins)`` (enables strict out-of-fold calibration) or ``(n_bins,)``
            (pooled fallback).
        image_ids: Sequence of image identifiers aligned 1-to-1 with ``responses_df.index``
            (used to assign deterministic CRC32 folds matching FP histogram logging).
        fold_ids: Optional precomputed integer fold array in ``0 .. n_folds - 1`` aligned
            with ``responses_df.index``. Takes precedence over ``image_ids``.
        config: Optional :class:`CalibrationConfig`.
        missing_fp_policy: Action if a column in ``responses_df`` is absent from
            ``fp_histograms``: ``"raise"`` (default) or ``"passthrough"``.

    Returns:
        :class:`CalibrationResult` containing the calibrated float32 response matrix,
        per-model calibration diagnostics (Raw ECE vs. Out-of-Fold Calibrated ECE and
        rank-preservation checks), and per-model reliability curves.
    """
    cfg = config or CalibrationConfig()
    n_items = len(responses_df)
    model_cols = [str(c) for c in responses_df.columns]

    # Resolve item-to-fold assignment
    if fold_ids is not None:
        item_folds = np.asarray(fold_ids, dtype=np.int32)
        if item_folds.shape != (n_items,):
            raise ValueError(f"fold_ids shape {item_folds.shape} != responses_df rows ({n_items},).")
    elif image_ids is not None:
        if len(image_ids) != n_items:
            raise ValueError(f"image_ids length {len(image_ids)} != responses_df rows {n_items}.")
        item_folds = assign_deterministic_image_folds(image_ids, n_folds=cfg.n_folds)
    else:
        item_folds = None

    out_cols: dict[str, np.ndarray] = {}
    summary_rows: list[dict[str, Any]] = []
    curves_by_model: dict[str, pd.DataFrame] = {}

    for m_id in model_cols:
        raw_vec = pd.to_numeric(responses_df[m_id], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        raw_vec = np.clip(raw_vec, 0.0, 1.0)
        pos_mask = raw_vec > cfg.min_score_eps

        if m_id not in fp_histograms:
            if missing_fp_policy == "passthrough":
                out_cols[m_id] = raw_vec.astype(np.float32)
                summary_rows.append({
                    "subject_id": m_id,
                    "mode": "passthrough",
                    "n_tp_pos": int(np.sum(pos_mask)),
                    "n_fp_total": 0,
                    "raw_mean_all": round(float(np.mean(raw_vec)), 4),
                    "cal_mean_all": round(float(np.mean(raw_vec)), 4),
                    "raw_mean_pos": round(float(np.mean(raw_vec[pos_mask])), 4) if np.any(pos_mask) else 0.0,
                    "cal_mean_pos": round(float(np.mean(raw_vec[pos_mask])), 4) if np.any(pos_mask) else 0.0,
                    "raw_ece_det": np.nan,
                    "cal_ece_oof_det": np.nan,
                    "spearman_pos_rank": 1.0,
                })
                continue
            raise KeyError(
                f"Model '{m_id}' missing from fp_histograms (available: {sorted(fp_histograms.keys())[:8]}...)."
            )

        fp_h = np.asarray(fp_histograms[m_id], dtype=np.float64)
        if fp_h.ndim == 2:
            n_folds_m, n_bins_m = fp_h.shape
            use_oof = (item_folds is not None) and (n_folds_m >= 2)
        elif fp_h.ndim == 1:
            n_folds_m, n_bins_m = 1, fp_h.shape[0]
            use_oof = False
        else:
            raise ValueError(f"Expected 1D or 2D FP histogram for '{m_id}', got shape {fp_h.shape}.")

        bin_edges = build_score_bin_edges(n_bins_m)
        centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
        cal_vec = np.zeros(n_items, dtype=np.float64)

        if use_oof and item_folds is not None:
            # Build per-fold TP histograms strictly over positive matched confidences
            tp_folds = np.zeros((n_folds_m, n_bins_m), dtype=np.float64)
            for k in range(n_folds_m):
                mk = pos_mask & (item_folds == k)
                if np.any(mk):
                    tp_folds[k], _ = np.histogram(raw_vec[mk], bins=bin_edges)

            tp_total = np.sum(tp_folds, axis=0)
            fp_total = np.sum(fp_h, axis=0)

            # Out-of-fold PAVA transform: fold k is calibrated strictly using folds != k
            oof_bin_pred_weighted = np.zeros(n_bins_m, dtype=np.float64)
            oof_bin_weights = np.zeros(n_bins_m, dtype=np.float64)

            for k in range(n_folds_m):
                tp_train = tp_total - tp_folds[k]
                fp_train = fp_total - fp_h[k]
                iso_k, _ = fit_isotonic_precision_calibrator(
                    tp_train,
                    fp_train,
                    bin_edges,
                    y_min=cfg.y_min,
                    y_max=cfg.y_max,
                    anchor_zero_weight=cfg.anchor_zero_weight,
                )
                mk = pos_mask & (item_folds == k)
                if np.any(mk):
                    cal_vec[mk] = np.asarray(iso_k.predict(raw_vec[mk]), dtype=np.float64)

                # Track out-of-fold bin predictions weighted by held-out fold k detection counts
                fold_k_tot = tp_folds[k] + fp_h[k]
                pred_centers_k = np.asarray(iso_k.predict(centers), dtype=np.float64)
                oof_bin_pred_weighted += pred_centers_k * fold_k_tot
                oof_bin_weights += fold_k_tot

            # Fit full-data reliability curve for visualization & inspection
            _, curve_df = fit_isotonic_precision_calibrator(
                tp_total,
                fp_total,
                bin_edges,
                y_min=cfg.y_min,
                y_max=cfg.y_max,
                anchor_zero_weight=cfg.anchor_zero_weight,
            )
            mode_str = f"oof_{n_folds_m}fold_pava"
        else:
            tp_total, _ = np.histogram(raw_vec[pos_mask], bins=bin_edges) if np.any(pos_mask) else (np.zeros(n_bins_m), bin_edges)
            fp_total = np.sum(fp_h, axis=0) if fp_h.ndim == 2 else fp_h
            iso_all, curve_df = fit_isotonic_precision_calibrator(
                tp_total,
                fp_total,
                bin_edges,
                y_min=cfg.y_min,
                y_max=cfg.y_max,
                anchor_zero_weight=cfg.anchor_zero_weight,
            )
            if np.any(pos_mask):
                cal_vec[pos_mask] = np.asarray(iso_all.predict(raw_vec[pos_mask]), dtype=np.float64)
            oof_bin_weights = tp_total + fp_total
            oof_bin_pred_weighted = np.asarray(iso_all.predict(centers), dtype=np.float64) * oof_bin_weights
            mode_str = "pooled_pava"

        if cfg.preserve_exact_zeros:
            cal_vec = np.where(pos_mask, cal_vec, 0.0)
        cal_vec = np.clip(cal_vec, cfg.y_min, cfg.y_max)
        out_cols[m_id] = cal_vec.astype(np.float32)

        # Calibration error metrics across all active detections (weighted by TP + FP counts)
        det_tot = tp_total + fp_total
        act = det_tot > 0.0
        if np.any(act):
            emp_p = tp_total[act] / det_tot[act]
            w_norm = det_tot[act] / float(np.sum(det_tot[act]))
            raw_ece = float(np.sum(w_norm * np.abs(centers[act] - emp_p)))
            oof_pred_act = oof_bin_pred_weighted[act] / np.maximum(oof_bin_weights[act], 1.0)
            cal_ece_oof = float(np.sum(w_norm * np.abs(oof_pred_act - emp_p)))
        else:
            raw_ece, cal_ece_oof = np.nan, np.nan

        if int(np.sum(pos_mask)) > 5 and np.std(raw_vec[pos_mask]) > 1e-8 and np.std(cal_vec[pos_mask]) > 1e-8:
            rho_rank = float(spearmanr(raw_vec[pos_mask], cal_vec[pos_mask]).statistic)
        else:
            rho_rank = 1.0

        curve_df["oof_isotonic_precision"] = np.where(
            oof_bin_weights > 0.0,
            oof_bin_pred_weighted / np.maximum(oof_bin_weights, 1.0),
            curve_df["isotonic_precision"],
        )
        curves_by_model[m_id] = curve_df

        summary_rows.append({
            "subject_id": m_id,
            "mode": mode_str,
            "n_tp_pos": int(np.sum(pos_mask)),
            "n_fp_total": int(round(float(np.sum(fp_total)))),
            "raw_mean_all": round(float(np.mean(raw_vec)), 4),
            "cal_mean_all": round(float(np.mean(cal_vec)), 4),
            "raw_mean_pos": round(float(np.mean(raw_vec[pos_mask])), 4) if np.any(pos_mask) else 0.0,
            "cal_mean_pos": round(float(np.mean(cal_vec[pos_mask])), 4) if np.any(pos_mask) else 0.0,
            "raw_ece_det": round(raw_ece, 4) if np.isfinite(raw_ece) else np.nan,
            "cal_ece_oof_det": round(cal_ece_oof, 4) if np.isfinite(cal_ece_oof) else np.nan,
            "spearman_pos_rank": round(rho_rank, 5),
        })

    cal_df = pd.DataFrame(out_cols, index=responses_df.index)
    cal_df.index.name = responses_df.index.name or "item_id"

    return CalibrationResult(
        calibrated_responses=cal_df,
        summary=pd.DataFrame(summary_rows),
        curves=curves_by_model,
        config=cfg,
        metadata={"n_items": int(n_items), "n_models": int(len(model_cols))},
    )


# =============================================================================
# PUBLICATION FIGURE: CROSS-PARADIGM RELIABILITY CURVES & ECE COMPARISON
# =============================================================================
def plot_calibration_curves(
    cal_result: CalibrationResult,
    *,
    model_to_paradigm: dict[str, str] | None = None,
    title: str | None = None,
    out_dir: str | Path | None = None,
    stem: str = "fig_empirical_precision_calibration",
) -> Any:
    """Renders a 1x2 publication figure showing Cross-Paradigm Calibration Curves & ECE drop.

    - **Panel (a):** Raw Detector Score :math:`s` vs. Empirical Isotonic Precision
      :math:`\\mathbb{P}(\\mathrm{TP} \\mid s)` colored by architectural paradigm (diagonal =
      perfect calibration; below = Softmax overconfidence; above = Focal underconfidence).
    - **Panel (b):** Raw Detection ECE vs. Out-of-Fold Calibrated ECE grouped by paradigm.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from irtxai.viz.style import get_group_colors, save_figure, use_publication_style

    df_sum = cal_result.summary.copy()
    if model_to_paradigm is not None:
        df_sum["paradigm"] = df_sum["subject_id"].map(lambda m: model_to_paradigm.get(str(m), "Other"))
    else:
        df_sum["paradigm"] = "All Models"

    paradigms = list(dict.fromkeys(df_sum["paradigm"].astype(str).tolist()))
    p_colors = get_group_colors(paradigms)

    with use_publication_style():
        fig, (ax_rel, ax_ece) = plt.subplots(1, 2, figsize=(13.6, 5.0))

        # --- Panel (a): Reliability Curves s -> P(TP | s) ---
        ax_rel.plot([0.0, 1.0], [0.0, 1.0], color="#222222", linestyle="--", linewidth=1.2, label="Perfect Calibration ($y=x$)", zorder=1)
        seen_par: set[str] = set()
        for m_id, df_c in cal_result.curves.items():
            par = model_to_paradigm.get(m_id, "All Models") if model_to_paradigm else "All Models"
            act = df_c["n_total"] > 0
            if not act.any():
                continue
            lbl = par if par not in seen_par else None
            seen_par.add(par)
            ax_rel.plot(
                df_c.loc[act, "bin_center"],
                df_c.loc[act, "isotonic_precision"],
                color=p_colors[par],
                linewidth=1.65,
                alpha=0.78,
                label=lbl,
                zorder=3,
            )

        ax_rel.set_xlim(0.0, 1.0)
        ax_rel.set_ylim(0.0, 1.02)
        ax_rel.set_xlabel("Raw Detector Confidence Score ($s$)")
        ax_rel.set_ylabel(r"Empirical Isotonic Precision $\hat{f}_m(s) \approx \mathbb{P}(\mathrm{TP} \mid s)$")
        ax_rel.set_title("(a) Cross-Paradigm Empirical Precision Curves (PAVA)", fontweight="bold")
        ax_rel.grid(True, linestyle=":", alpha=0.45)
        ax_rel.legend(loc="lower right", frameon=True, fontsize=7.6)

        # --- Panel (b): Raw vs. OOF Calibrated ECE by Paradigm ---
        ece_agg = (
            df_sum.groupby("paradigm", as_index=False)
            .agg(
                n_models=("subject_id", "size"),
                raw_ece=("raw_ece_det", "mean"),
                cal_ece=("cal_ece_oof_det", "mean"),
            )
            .sort_values("raw_ece", ascending=False)
            .reset_index(drop=True)
        )
        xs = np.arange(len(ece_agg))
        bw = 0.36
        bar_cols = [p_colors[p] for p in ece_agg["paradigm"]]
        ax_ece.bar(
            xs - bw / 2, ece_agg["raw_ece"], width=bw, color=bar_cols, alpha=0.42,
            edgecolor="black", linewidth=0.7, hatch="//", label="Raw Confidence ECE",
        )
        ax_ece.bar(
            xs + bw / 2, ece_agg["cal_ece"], width=bw, color=bar_cols, alpha=0.92,
            edgecolor="black", linewidth=0.8, label="Out-of-Fold Calibrated ECE",
        )
        for i, r in ece_agg.iterrows():
            if np.isfinite(r["raw_ece"]):
                ax_ece.text(i - bw / 2, r["raw_ece"] + 0.005, f"{r['raw_ece']:.3f}", ha="center", va="bottom", fontsize=7.3)
            if np.isfinite(r["cal_ece"]):
                ax_ece.text(i + bw / 2, r["cal_ece"] + 0.005, f"{r['cal_ece']:.3f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold")

        ax_ece.set_xticks(xs)
        ax_ece.set_xticklabels([f"{r['paradigm']}\n(n={int(r['n_models'])})" for _, r in ece_agg.iterrows()], fontsize=8.0)
        ax_ece.set_ylabel("Mean Detection Calibration Error (ECE)")
        ax_ece.set_ylim(0.0, max(0.05, float(ece_agg["raw_ece"].max()) * 1.22))
        ax_ece.set_title("(b) Pre- vs. Post-Calibration Alignment Error", fontweight="bold")
        ax_ece.grid(True, axis="y", linestyle=":", alpha=0.45)
        ax_ece.legend(loc="upper right", frameon=True, fontsize=8.0)

        if title:
            fig.suptitle(title, fontweight="bold", y=0.992)
            fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
        else:
            fig.tight_layout()

    if out_dir is not None:
        save_figure(fig, out_dir, stem, close=False)
    return fig
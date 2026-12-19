"""Pure, stateless Logit-Space Signal Detection Theory (Logit-SDT) Epistemic Discount.

Operates strictly on in-memory DataFrames / NumPy arrays with zero file-system or domain
assumptions, supporting:
  - Longitudinal trajectories (per-model ``terminal``, ``min-active``, or ``causal`` baselines)
  - Cross-sectional model zoos (``causal`` or pool-wide ``min-active`` baselines)
  - Closed-set classification / non-FP tasks (``method="none"`` or ``gamma=0.0`` pass-through)

Compatible with Python >= 3.10.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from irtxai.schemas import DiscountConfig


@dataclass
class DiscountResult:
    """Typed container returned by :func:`apply_epistemic_discount`."""

    discounted_responses: pd.DataFrame
    csr_table: pd.DataFrame
    summary: pd.DataFrame
    config: DiscountConfig


def apply_logit_shift(
    raw_matrix: np.ndarray,
    delta_vec: np.ndarray,
    *,
    prob_clip_eps: float = 1e-5,
    preserve_exact_zeros: bool = True,
) -> np.ndarray:
    """Applies a column-wise logit shift ``delta_vec`` (shape ``(M,)``) to ``raw_matrix`` (shape ``(N, M)``).

    Computes ``P_adj = sigmoid(logit(P_raw) - delta)`` in float64 and returns float32 to
    keep memory and disk footprints compact without losing confidence precision.
    """
    raw = np.asarray(raw_matrix, dtype=np.float64)
    delta = np.asarray(delta_vec, dtype=np.float64)
    if delta.ndim != 1 or delta.shape[0] != raw.shape[1]:
        raise ValueError(
            f"delta_vec shape {delta.shape} does not match raw_matrix column count {raw.shape[1]}."
        )

    clipped = np.clip(raw, prob_clip_eps, 1.0 - prob_clip_eps)
    logits_raw = np.log(clipped / (1.0 - clipped))
    logits_adj = np.clip(logits_raw - delta[None, :], -100.0, 100.0)
    adjusted = 1.0 / (1.0 + np.exp(-logits_adj))

    if preserve_exact_zeros:
        adjusted = np.where(raw <= prob_clip_eps, 0.0, adjusted)
    return adjusted.astype(np.float32)


def compute_csr_and_delta(
    tp_energy: np.ndarray,
    fp_energy: np.ndarray,
    config: DiscountConfig,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Computes Clutter-to-Signal Ratio ``CSR(t)``, reference baseline ``CSR_base``, and logit shift ``delta(t)``.

    Args:
        tp_energy: 1D array of summed True Positive confidences on the evaluation split, ordered chronologically
            (or across models in a cross-sectional pool).
        fp_energy: 1D array of summed open-set False Positive confidences aligned to ``tp_energy``.
        config: Validated :class:`DiscountConfig`.

    Returns:
        Tuple ``(csr, csr_base, delta_vec)``.
    """
    tp = np.asarray(tp_energy, dtype=np.float64)
    fp = np.asarray(fp_energy, dtype=np.float64)
    if tp.shape != fp.shape or tp.ndim != 1:
        raise ValueError(f"tp_energy {tp.shape} and fp_energy {fp.shape} must be matching 1D arrays.")

    csr = fp / (tp + config.epsilon)

    if config.method == "none" or config.gamma <= 0.0 or np.all(fp <= 0.0):
        return csr, float(np.nanmean(csr)) if len(csr) > 0 else 1.0, np.zeros_like(csr, dtype=np.float64)

    n = len(csr)
    if config.baseline == "causal":
        csr_base = max(float(config.causal_csr0), 1e-4)
    elif config.baseline == "min-active":
        max_tp = float(np.max(tp)) if n > 0 else 0.0
        active_mask = tp >= (config.active_tp_fraction * max_tp)
        win = min(config.rolling_window, max(1, n))
        csr_roll = pd.Series(csr).rolling(win, min_periods=1, center=True).median().to_numpy(dtype=np.float64)
        if np.any(active_mask):
            csr_base = float(np.min(csr_roll[active_mask]))
        else:
            csr_base = float(np.min(csr_roll))
        csr_base = max(csr_base, 1e-4)
    else:
        # 'terminal': final `terminal_fraction` window (Paper 1 exact rule)
        late_n = max(1, min(n, max(5, int(round(config.terminal_fraction * n)))))
        csr_base = max(float(np.mean(csr[-late_n:])), 1e-4)

    csr_ratio = np.maximum(1.0, csr / csr_base)
    delta_vec = config.gamma * np.log(csr_ratio)
    return csr, csr_base, delta_vec


def apply_epistemic_discount(
    responses_df: pd.DataFrame,
    fp_energy_by_subject: dict[str, float] | pd.Series | None = None,
    *,
    subjects_meta: pd.DataFrame | None = None,
    eval_mask: np.ndarray | pd.Series | None = None,
    config: DiscountConfig | None = None,
    subject_col: str = "subject_id",
    group_col: str | None = "model_name",
    order_col: str | None = "epoch",
    fp_col: str = "fp_energy",
) -> DiscountResult:
    """Applies the Logit-SDT Epistemic Discount to a wide response matrix ``(n_items x n_subjects)``.

    Args:
        responses_df: Wide DataFrame indexed by ``item_id`` whose columns are ``subject_id``s
            with continuous response probabilities in ``[0, 1]``.
        fp_energy_by_subject: Optional mapping or Series ``subject_id -> E_FP`` (summed open-set
            false-positive confidence energy on the evaluation split). If omitted, ``subjects_meta``
            is checked for ``fp_col``.
        subjects_meta: Optional DataFrame describing each examinee (columns: ``subject_id``, and
            optionally ``model_name`` for grouping longitudinal trajectories, ``epoch`` for
            chronological ordering, and ``fp_energy``). When omitted, all columns of
            ``responses_df`` are treated as a single group in column order.
        eval_mask: Optional boolean mask over ``responses_df`` rows restricting ``E_TP`` calibration
            strictly to the unseen evaluation/test split (the derived ``delta`` is still applied to
            all rows so train/val/test share the identical calibrated logit shift).
        config: Validated :class:`DiscountConfig` (defaults to ``min-active``, ``gamma=1.0``).
        subject_col: Column name for subject IDs inside ``subjects_meta``.
        group_col: Column name for grouping trajectories (e.g., ``'model_name'``). Set to ``None``
            for cross-sectional model zoos.
        order_col: Column name for chronological sorting within each group (e.g., ``'epoch'``).
        fp_col: Column name for FP energy inside ``subjects_meta``.

    Returns:
        :class:`DiscountResult` containing the discounted float32 response matrix, per-subject
        CSR & logit-shift trajectory table, and per-group summary diagnostics.
    """
    cfg = config or DiscountConfig()
    subject_ids = [str(c) for c in responses_df.columns]

    # Resolve row mask used to compute E_TP
    if eval_mask is None:
        ev_mask = np.ones(len(responses_df), dtype=bool)
    else:
        ev_mask = np.asarray(eval_mask, dtype=bool)
        if ev_mask.shape != (len(responses_df),):
            raise ValueError(f"eval_mask length {len(ev_mask)} != responses_df rows {len(responses_df)}.")
        if not np.any(ev_mask):
            raise ValueError("eval_mask selects 0 rows.")

    # Build canonical subject metadata table aligned to responses_df.columns
    if subjects_meta is not None:
        meta = subjects_meta.copy()
        meta[subject_col] = meta[subject_col].astype(str)
        meta = meta[meta[subject_col].isin(subject_ids)].drop_duplicates(subset=[subject_col])
        meta = meta.set_index(subject_col).reindex(subject_ids).reset_index()
    else:
        meta = pd.DataFrame({subject_col: subject_ids})

    # Attach FP energy vector
    if fp_energy_by_subject is not None:
        fp_map = (
            fp_energy_by_subject.to_dict()
            if isinstance(fp_energy_by_subject, pd.Series)
            else dict(fp_energy_by_subject)
        )
        meta["_fp_energy"] = [float(fp_map.get(sid, 0.0)) for sid in meta[subject_col]]
    elif fp_col in meta.columns:
        meta["_fp_energy"] = meta[fp_col].fillna(0.0).astype(float).to_numpy()
    else:
        meta["_fp_energy"] = 0.0

    # Determine grouping (per-architecture longitudinal vs. single cross-sectional pool)
    use_group = group_col is not None and group_col in meta.columns and meta[group_col].notna().any()
    if use_group:
        meta["_group"] = meta[group_col].astype(str)
    else:
        meta["_group"] = "all_subjects"

    has_order = order_col is not None and order_col in meta.columns and meta[order_col].notna().any()

    out_df = responses_df.copy()
    csr_records: list[dict[str, Any]] = []
    summary_records: list[dict[str, Any]] = []

    for grp_name, grp_df in meta.groupby("_group", sort=False):
        if has_order:
            grp_df = grp_df.sort_values(order_col, kind="mergesort")

        cols_grp = grp_df[subject_col].tolist()
        raw_full = responses_df[cols_grp].fillna(0.0).to_numpy(dtype=np.float32)
        tp_energy = np.sum(raw_full[ev_mask, :], axis=0, dtype=np.float64)
        fp_energy = grp_df["_fp_energy"].to_numpy(dtype=np.float64)

        csr, csr_base, delta_vec = compute_csr_and_delta(tp_energy, fp_energy, cfg)
        adj_full = apply_logit_shift(
            raw_full,
            delta_vec,
            prob_clip_eps=cfg.prob_clip_eps,
            preserve_exact_zeros=cfg.preserve_exact_zeros,
        )
        out_df[cols_grp] = adj_full

        order_vals = grp_df[order_col].tolist() if has_order else list(range(len(cols_grp)))
        for sid, ord_v, tp_e, fp_e, c_v, d_v in zip(cols_grp, order_vals, tp_energy, fp_energy, csr, delta_vec):
            rec: dict[str, Any] = {
                "group": str(grp_name),
                subject_col: sid,
                "E_TP": float(tp_e),
                "E_FP": float(fp_e),
                "CSR": float(c_v),
                "CSR_Base": float(csr_base),
                "Delta_Logit": float(d_v),
            }
            if has_order:
                rec[order_col] = ord_v  # type: ignore[index]
            csr_records.append(rec)

        n_g = len(cols_grp)
        early_n = max(1, min(n_g, int(round(0.15 * n_g))))
        late_n = max(1, min(n_g, int(round(0.10 * n_g))))
        summary_records.append({
            "group": str(grp_name),
            "n_subjects": int(n_g),
            "CSR_First": round(float(csr[0]), 4),
            "CSR_Median": round(float(np.median(csr)), 4),
            "CSR_Base": round(float(csr_base), 4),
            "Delta_First": round(float(delta_vec[0]), 4),
            "Mean_Delta_Early": round(float(np.mean(delta_vec[:early_n])), 4),
            "Mean_Delta_Late": round(float(np.mean(delta_vec[-late_n:])), 4),
        })

    return DiscountResult(
        discounted_responses=out_df,
        csr_table=pd.DataFrame(csr_records),
        summary=pd.DataFrame(summary_records),
        config=cfg,
    )
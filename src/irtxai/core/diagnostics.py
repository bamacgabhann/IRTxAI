"""Multidimensional IRT (MIRT) Dimensionality Audit & Residual Diagnostics for ``irtxai``.

Implements Step 1 of the ``irtxai`` MIRT pipeline: empirically testing whether a 1D
Continuous IRT model satisfies local independence or leaves statistically significant
secondary latent dimensions that warrant 2D/K-D Exploratory or Bifactor MIRT.

Two complementary, fast ($O(N M^2)$) audits are provided:
  1. :func:`audit_residual_dimensionality` — Standardized 4PL/3PL-Upper Residual SVD +
     Horn's Parallel Analysis on :math:`Z_{i,m} = (P_{i,m} - \\hat{P}_{i,m}) / \\sqrt{\\max(\\hat{P}_{i,m}(1-\\hat{P}_{i,m}), 0.01)}`.
     Ideal for pooled cross-sectional model zoos (e.g., COCO-80) and converged multi-model snapshots.
  2. :func:`audit_dif_dimensionality` — Mean-Sigma Equated DIF SVD + Horn's Parallel Analysis
     on :math:`\\Delta \\tilde{b}_{i,m} = \\tilde{b}_{i,m} - \\bar{\\tilde{b}}_i`.
     Ideal for longitudinal multi-architecture studies (e.g., HLS Burn Scars 14-model GeoFM Zoo)
     where each architecture has its own equilibrated difficulty profile.

Both functions automatically compute:
  - Empirical singular values, eigenvalues, explained variance ratios, and Horn's Parallel
    Analysis null 95th-percentile eigenvalue thresholds (recommending latent rank ``K*``).
  - Yen's :math:`Q_3` local-dependence summary (mean absolute off-diagonal residual correlation).
  - Model/subject coordinates (scaled right singular vectors) for 2D latent capability biplots.
  - Item factor scores (left singular vectors) automatically correlated against physical
    covariates in ``characteristics_df`` to interpret every discovered latent axis.

Compatible with Python >= 3.10.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from irtxai.core.cirt import CIRTResult, continuous_logistic_4pl
from irtxai.core.equating import EquatingResult


@dataclass
class DimensionalityAuditResult:
    """Typed container returned by :func:`audit_residual_dimensionality` and :func:`audit_dif_dimensionality`."""

    audit_type: str  # "standardized_residual" or "equated_dif"
    n_items: int
    n_subjects: int
    n_significant_axes: int
    recommended_total_dims: int
    q3_mean_abs_corr: float
    q3_p95_abs_corr: float
    scree_table: pd.DataFrame
    subject_loadings: pd.DataFrame
    item_scores: pd.DataFrame
    feature_correlations: pd.DataFrame | None = None
    group_axis_summary: pd.DataFrame | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_markdown(self, out_path: str | Path | None = None, *, top_k_features: int = 8) -> str:
        """Formats a concise Markdown summary of the dimensionality audit."""
        lines: list[str] = [
            f"# MIRT Dimensionality Audit (`{self.audit_type}`)",
            (
                f"*Items: $n = {self.n_items:,}$ | Models/Subjects: $M = {self.n_subjects}$ | "
                f"Significant Secondary Axes (Horn's PA 95%): **{self.n_significant_axes}** | "
                f"Recommended Total Latent Dims $K^* = {self.recommended_total_dims}$*"
            ),
            (
                f"*Local Dependence (Off-Diagonal Model Residual $|r|$): "
                f"mean = `{self.q3_mean_abs_corr:.4f}`, P95 = `{self.q3_p95_abs_corr:.4f}`*"
            ),
            "",
            "## 1. Eigenvalue Scree & Horn's Parallel Analysis",
            self.scree_table.head(min(10, len(self.scree_table))).to_markdown(index=False),
            "",
            "## 2. Subject / Model Latent Coordinates (Top 3 Axes)",
            self.subject_loadings.to_markdown(index=False),
            "",
        ]

        if self.feature_correlations is not None and not self.feature_correlations.empty:
            lines.append("## 3. Physical Covariate Drivers of Discovered Latent Axes (Spearman $\\rho$)")
            axis_cols = [c for c in self.feature_correlations.columns if c.startswith("axis_")]
            for ax_col in axis_cols[:3]:
                sub = self.feature_correlations[["feature", ax_col]].dropna().copy()
                sub["_abs"] = sub[ax_col].abs()
                sub = sub.sort_values("_abs", ascending=False).head(top_k_features).drop(columns=["_abs"])
                lines.append(f"### {ax_col.replace('_', ' ').title()}")
                lines.append(sub.to_markdown(index=False))
                lines.append("")

        if self.group_axis_summary is not None and not self.group_axis_summary.empty:
            lines.extend([
                "## 4. Category / Group Mean Item Loadings on Discovered Axes",
                self.group_axis_summary.to_markdown(index=False),
                "",
            ])

        text = "\n".join(lines)
        if out_path is not None:
            p = Path(out_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text, encoding="utf-8")
        return text

    def save(self, out_dir: str | Path) -> Path:
        """Persists all audit tables and Markdown summary to ``out_dir``."""
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        self.scree_table.to_csv(d / "scree_parallel_analysis.csv", index=False)
        self.subject_loadings.to_csv(d / "subject_axis_loadings.csv", index=False)
        self.item_scores.to_parquet(d / "item_axis_scores.parquet", index=False)
        if self.feature_correlations is not None:
            self.feature_correlations.to_csv(d / "axis_feature_correlations.csv", index=False)
        if self.group_axis_summary is not None:
            self.group_axis_summary.to_csv(d / "axis_group_summary.csv", index=False)
        md_path = d / "mirt_dimensionality_report.md"
        self.to_markdown(md_path)
        return md_path


# =============================================================================
# CORE SVD + FAST HORN'S PARALLEL ANALYSIS ENGINE
# =============================================================================
def _horn_parallel_analysis_eigenvalues(
    mat_centered: np.ndarray,
    *,
    n_permutations: int = 30,
    percentile: float = 95.0,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Computes null eigenvalue thresholds via column-wise random permutation (Horn's PA).

    Exploits the Gram matrix :math:`G = X^\\top X / (N - 1) \\in \\mathbb{R}^{M \\times M}` so
    even $N = 36{,}000 \\times M = 40$ runs 30 permutations in ~0.15 seconds on CPU.

    Returns:
        Tuple ``(null_mean_eigs, null_pct_eigs)`` sorted descending of length ``min(N, M)``.
    """
    n_rows, n_cols = mat_centered.shape
    rank_max = min(n_rows, n_cols)
    denom = float(max(n_rows - 1, 1))
    rng = np.random.default_rng(random_state)

    perm_eigs = np.empty((n_permutations, rank_max), dtype=np.float64)
    work = np.empty_like(mat_centered, dtype=np.float64)

    for p_idx in range(n_permutations):
        for j in range(n_cols):
            # Independent permutation per column breaks all cross-model latent structure
            # while preserving each model's exact empirical marginal distribution.
            work[:, j] = mat_centered[rng.permutation(n_rows), j]
        work -= np.mean(work, axis=0, keepdims=True)
        if n_rows >= n_cols:
            gram = (work.T @ work) / denom
        else:
            gram = (work @ work.T) / denom
        ev = np.linalg.eigvalsh(gram)[::-1]
        perm_eigs[p_idx] = np.maximum(ev[:rank_max], 0.0)

    return np.mean(perm_eigs, axis=0), np.percentile(perm_eigs, percentile, axis=0)


def _correlate_item_axes_with_features(
    item_scores_df: pd.DataFrame,
    characteristics_df: pd.DataFrame | None,
    *,
    id_col: str = "item_id",
    feature_cols: list[str] | None = None,
    n_axes: int = 4,
) -> pd.DataFrame | None:
    """Computes Spearman rank correlations between discovered item axes and physical features."""
    if characteristics_df is None or characteristics_df.empty:
        return None

    df_c = characteristics_df.copy()
    if id_col not in df_c.columns:
        id_col = "item_id" if "item_id" in df_c.columns else ("id" if "id" in df_c.columns else "")
        if not id_col:
            return None

    df_c[id_col] = df_c[id_col].astype(str)
    df_c = df_c.drop_duplicates(subset=[id_col]).set_index(id_col)

    axis_cols = [f"axis_{k}" for k in range(1, n_axes + 1) if f"axis_{k}" in item_scores_df.columns]
    if not axis_cols:
        return None

    scores_idx = item_scores_df.set_index("item_id")[axis_cols]
    aligned = df_c.reindex(scores_idx.index)

    skip_meta = {
        "id", "item_id", "coco_ann_id", "coco_image_id", "category_id",
        "parent_patch_id", "superpixel_label", "year", "doy", "image_w", "image_h",
        "xmin", "ymin", "xmax", "ymax", "centroid_x_px", "centroid_y_px",
    }
    if feature_cols is not None:
        cand_cols = [c for c in feature_cols if c in aligned.columns]
    else:
        cand_cols = [
            c for c in aligned.columns
            if c not in skip_meta and pd.api.types.is_numeric_dtype(aligned[c])
        ]

    rows: list[dict[str, Any]] = []
    for feat in cand_cols:
        f_vals = pd.to_numeric(aligned[feat], errors="coerce").to_numpy(dtype=np.float64)
        valid_f = np.isfinite(f_vals)
        if int(np.sum(valid_f)) < 25 or float(np.nanstd(f_vals[valid_f])) < 1e-10:
            continue
        rec: dict[str, Any] = {"feature": feat, "n_valid": int(np.sum(valid_f))}
        for ax_col in axis_cols:
            a_vals = scores_idx[ax_col].to_numpy(dtype=np.float64)
            ok = valid_f & np.isfinite(a_vals)
            if int(np.sum(ok)) >= 25:
                rho = float(spearmanr(f_vals[ok], a_vals[ok]).statistic)
                rec[ax_col] = round(rho, 4) if np.isfinite(rho) else np.nan
            else:
                rec[ax_col] = np.nan
        rows.append(rec)

    if not rows:
        return None
    df_out = pd.DataFrame(rows)
    if "axis_1" in df_out.columns:
        df_out = df_out.reindex(df_out["axis_1"].abs().sort_values(ascending=False).index).reset_index(drop=True)
    return df_out


def _summarize_axes_by_group(
    item_scores_df: pd.DataFrame,
    characteristics_df: pd.DataFrame | None,
    group_col: str | None,
    *,
    id_col: str = "item_id",
    n_axes: int = 3,
    min_group_n: int = 20,
) -> pd.DataFrame | None:
    """Computes mean item loadings per categorical group (e.g., COCO ``supercategory`` or ``class_name``)."""
    if characteristics_df is None or not group_col or group_col not in characteristics_df.columns:
        return None

    df_c = characteristics_df.copy()
    if id_col not in df_c.columns:
        id_col = "item_id" if "item_id" in df_c.columns else ("id" if "id" in df_c.columns else "")
        if not id_col:
            return None

    df_c[id_col] = df_c[id_col].astype(str)
    grp_map = df_c.drop_duplicates(subset=[id_col]).set_index(id_col)[group_col]
    axis_cols = [f"axis_{k}" for k in range(1, n_axes + 1) if f"axis_{k}" in item_scores_df.columns]
    if not axis_cols:
        return None

    work = item_scores_df[["item_id", *axis_cols]].copy()
    work[group_col] = work["item_id"].map(grp_map)
    work = work.dropna(subset=[group_col])
    if work.empty:
        return None

    agg = work.groupby(group_col, as_index=False).agg(
        n_items=("item_id", "size"),
        **{c: (c, "mean") for c in axis_cols},
    )
    agg = agg[agg["n_items"] >= min_group_n].sort_values(axis_cols[0], ascending=False).reset_index(drop=True)
    for c in axis_cols:
        agg[c] = agg[c].round(4)
    return agg if not agg.empty else None


def _run_matrix_svd_audit(
    matrix: np.ndarray,
    item_ids: list[str],
    subject_ids: list[str],
    *,
    audit_type: str,
    standardize_columns: bool = False,
    subject_meta: pd.DataFrame | None = None,
    characteristics_df: pd.DataFrame | None = None,
    feature_cols: list[str] | None = None,
    item_group_col: str | None = None,
    n_axes_keep: int = 5,
    n_permutations: int = 30,
    pa_percentile: float = 95.0,
    pa_ratio_margin: float = 1.05,
    random_state: int = 42,
    extra_metadata: dict[str, Any] | None = None,
) -> DimensionalityAuditResult:
    """Shared vectorized SVD + Horn's Parallel Analysis core for both residual and DIF audits."""
    mat = np.asarray(matrix, dtype=np.float64)
    if mat.ndim != 2:
        raise ValueError(f"Expected 2D matrix (n_items, n_subjects), got shape {mat.shape}.")
    n_items, n_subjects = mat.shape
    if n_items < 10 or n_subjects < 3:
        raise ValueError(
            f"Dimensionality audit requires at least 10 items and 3 subjects; got ({n_items}, {n_subjects})."
        )

    # Replace rare non-finite entries cleanly with column mean (0 after centering)
    mat_clean = np.where(np.isfinite(mat), mat, np.nan)
    col_means = np.nanmean(mat_clean, axis=0)
    col_means = np.where(np.isfinite(col_means), col_means, 0.0)
    nan_rows, nan_cols = np.where(np.isnan(mat_clean))
    if len(nan_rows) > 0:
        mat_clean[nan_rows, nan_cols] = col_means[nan_cols]
    mat_centered = mat_clean - np.mean(mat_clean, axis=0, keepdims=True)

    # Local dependence Q3 proxy: off-diagonal subject-by-subject residual correlations
    col_stds = np.std(mat_centered, axis=0)
    valid_cols = col_stds > 1e-10
    if int(np.sum(valid_cols)) >= 2:
        corr_m = np.corrcoef(mat_centered[:, valid_cols], rowvar=False)
        off_diag = np.abs(corr_m[np.triu_indices_from(corr_m, k=1)])
        off_diag = off_diag[np.isfinite(off_diag)]
        q3_mean = float(np.mean(off_diag)) if len(off_diag) > 0 else 0.0
        q3_p95 = float(np.percentile(off_diag, 95)) if len(off_diag) > 0 else 0.0
    else:
        q3_mean, q3_p95 = 0.0, 0.0

    # Standard correlation-matrix PCA/PA prevents any single high-variance model from dominating Axis 1
    if standardize_columns:
        safe_sd = np.where(valid_cols, col_stds, 1.0)
        mat_svd = mat_centered / safe_sd[None, :]
    else:
        mat_svd = mat_centered

    # Economy SVD (never allocates N x N!)
    u_mat, s_vals, vt_mat = np.linalg.svd(mat_svd, full_matrices=False)
    denom = float(max(n_items - 1, 1))
    obs_eigs = (s_vals ** 2) / denom
    total_var = float(np.sum(obs_eigs))
    var_ratio = obs_eigs / max(total_var, 1e-12)
    cum_var = np.cumsum(var_ratio)

    # Deterministic sign convention: largest-magnitude subject loading on each axis is positive
    n_comp = len(s_vals)
    for k in range(n_comp):
        max_j = int(np.argmax(np.abs(vt_mat[k])))
        if vt_mat[k, max_j] < 0.0:
            vt_mat[k] = -vt_mat[k]
            u_mat[:, k] = -u_mat[:, k]

    # Horn's Parallel Analysis null eigenvalue thresholds
    null_mean, null_pct = _horn_parallel_analysis_eigenvalues(
        mat_svd,
        n_permutations=n_permutations,
        percentile=pa_percentile,
        random_state=random_state,
    )

    # A component is significant if it exceeds Horn's PA 95th percentile * margin AND explains >= 2% variance
    sig_mask = (obs_eigs > (null_pct * pa_ratio_margin)) & (var_ratio >= 0.02)
    # Count contiguous leading significant axes (standard scree / PA stopping rule)
    n_sig = 0
    for is_s in sig_mask:
        if bool(is_s):
            n_sig += 1
        else:
            break

    # In a standardized residual or DIF matrix, the 1st dimension has ALREADY been removed
    rec_total_dims = 1 + n_sig

    scree_df = pd.DataFrame({
        "component": np.arange(1, n_comp + 1, dtype=int),
        "eigenvalue": np.round(obs_eigs, 5),
        "null_mean_eig": np.round(null_mean, 5),
        f"null_p{int(pa_percentile)}_eig": np.round(null_pct, 5),
        "var_explained_pct": np.round(100.0 * var_ratio, 2),
        "cum_var_pct": np.round(100.0 * cum_var, 2),
        "significant_pa": sig_mask,
    })

    # Subject/model loadings (V * sqrt(eigenvalue)) and standardized item scores (U * sqrt(N))
    k_keep = min(max(1, n_axes_keep), n_comp)
    subj_load_mat = vt_mat[:k_keep].T * np.sqrt(np.maximum(obs_eigs[:k_keep], 0.0))[None, :]
    subj_df = pd.DataFrame({"subject_id": [str(s) for s in subject_ids]})
    if subject_meta is not None and not subject_meta.empty:
        sm = subject_meta.copy()
        key_c = "subject_id" if "subject_id" in sm.columns else ("group" if "group" in sm.columns else sm.columns[0])
        sm[key_c] = sm[key_c].astype(str)
        sm = sm.drop_duplicates(subset=[key_c]).set_index(key_c).reindex(subj_df["subject_id"])
        for extra_c in ("paradigm", "family", "theta", "outfit_mse", "f1_at_050", "burn_iou"):
            if extra_c in sm.columns:
                subj_df[extra_c] = sm[extra_c].to_numpy()
    for k in range(k_keep):
        subj_df[f"axis_{k + 1}"] = np.round(subj_load_mat[:, k], 4)

    # Item scores normalized to unit variance for clean physical interpretation & EIRT downstream use
    item_scale = np.sqrt(float(n_items))
    item_scores_df = pd.DataFrame({"item_id": [str(i) for i in item_ids]})
    for k in range(k_keep):
        item_scores_df[f"axis_{k + 1}"] = (u_mat[:, k] * item_scale).astype(np.float32)

    feat_corr_df = _correlate_item_axes_with_features(
        item_scores_df,
        characteristics_df,
        feature_cols=feature_cols,
        n_axes=min(k_keep, 4),
    )
    grp_sum_df = _summarize_axes_by_group(
        item_scores_df,
        characteristics_df,
        item_group_col,
        n_axes=min(k_keep, 3),
    )

    return DimensionalityAuditResult(
        audit_type=audit_type,
        n_items=n_items,
        n_subjects=n_subjects,
        n_significant_axes=int(n_sig),
        recommended_total_dims=int(rec_total_dims),
        q3_mean_abs_corr=q3_mean,
        q3_p95_abs_corr=q3_p95,
        scree_table=scree_df,
        subject_loadings=subj_df,
        item_scores=item_scores_df,
        feature_correlations=feat_corr_df,
        group_axis_summary=grp_sum_df,
        metadata=extra_metadata or {},
    )


# =============================================================================
# PUBLIC API: 1) STANDARDIZED RESIDUAL SVD  &  2) EQUATED DIF SVD
# =============================================================================
def audit_residual_dimensionality(
    responses_df: pd.DataFrame,
    cirt_result: CIRTResult | None = None,
    *,
    item_params_df: pd.DataFrame | None = None,
    subject_evals_df: pd.DataFrame | None = None,
    subject_ids: list[str] | None = None,
    characteristics_df: pd.DataFrame | None = None,
    feature_cols: list[str] | None = None,
    item_group_col: str | None = None,
    var_floor: float = 0.01,
    standardize_columns: bool = False,
    n_axes_keep: int = 5,
    n_permutations: int = 30,
    pa_percentile: float = 95.0,
    random_state: int = 42,
) -> DimensionalityAuditResult:
    """Runs Standardized 4PL/3PL-Upper Residual SVD + Horn's Parallel Analysis.

    Computes :math:`Z_{i,m} = (P_{i,m} - \\hat{P}_{i,m}(\\hat{\\theta}_m)) / \\sqrt{\\max(\\hat{P}_{i,m}(1 - \\hat{P}_{i,m}), \\text{var\\_floor})}`
    and tests whether residual variance contains statistically significant multidimensional
    factors beyond the fitted 1D latent ability :math:`\\theta_m`.

    Args:
        responses_df: Wide DataFrame indexed by ``item_id`` with subject columns in ``[0, 1]``.
        cirt_result: Fitted cross-sectional :class:`CIRTResult` (or supply ``item_params_df``
            and ``subject_evals_df`` directly).
        item_params_df: Optional item bank DataFrame with columns ``(item_id, a, b, c, d)``.
        subject_evals_df: Optional subject table with columns ``(subject_id, theta)``.
        subject_ids: Optional subset of subject IDs to audit (e.g., the 31 YOLO models in COCO-80).
        characteristics_df: Optional physical covariates table for interpreting latent axes.
        feature_cols: Optional explicit list of covariate columns to correlate against axes.
        item_group_col: Optional categorical column (e.g., ``'supercategory'``, ``'class_name'``)
            for summarizing mean item loadings per group.
        var_floor: Stabilizing variance floor matching ``compute_outfit_mse`` (default ``0.01``).
        n_axes_keep: Number of top latent axes to retain in tables (default ``5``).
        n_permutations: Horn's Parallel Analysis permutation draws (default ``30``).
        pa_percentile: Null eigenvalue percentile threshold (default ``95.0``).
        random_state: Random seed for reproducible permutations.
    """
    if item_params_df is None:
        if cirt_result is None or not cirt_result.item_params:
            raise ValueError("Provide either `cirt_result` or explicit `item_params_df` & `subject_evals_df`.")
        first_grp = next(iter(cirt_result.item_params.keys()))
        item_params_df = cirt_result.item_params[first_grp]
    if subject_evals_df is None:
        if cirt_result is None:
            raise ValueError("Provide either `cirt_result` or `subject_evals_df`.")
        subject_evals_df = cirt_result.subject_evals

    # Align item IDs cleanly
    resp = responses_df.copy()
    resp.index = resp.index.astype(str)
    ip = item_params_df.copy()
    id_c = "item_id" if "item_id" in ip.columns else ("id" if "id" in ip.columns else ip.columns[0])
    ip[id_c] = ip[id_c].astype(str)
    ip = ip.drop_duplicates(subset=[id_c]).set_index(id_c)

    common_items = [i for i in ip.index if i in resp.index]
    if len(common_items) < 10:
        raise ValueError(f"Only {len(common_items)} overlapping items between responses_df and item_params_df.")
    ip = ip.reindex(common_items)
    resp = resp.reindex(common_items)

    # Align subject IDs cleanly
    se = subject_evals_df.copy()
    se["subject_id"] = se["subject_id"].astype(str)
    avail_subjs = [s for s in se["subject_id"].tolist() if s in resp.columns]
    if subject_ids is not None:
        wanted = {str(s) for s in subject_ids}
        avail_subjs = [s for s in avail_subjs if s in wanted]
    if len(avail_subjs) < 3:
        raise ValueError(f"Need >= 3 overlapping subjects for residual SVD; found {len(avail_subjs)}.")

    se_aligned = se.drop_duplicates(subset=["subject_id"]).set_index("subject_id").reindex(avail_subjs).reset_index()

    a = ip["a"].to_numpy(dtype=np.float64)[:, None]
    b = ip["b"].to_numpy(dtype=np.float64)[:, None]
    c = ip["c"].to_numpy(dtype=np.float64)[:, None]
    d = ip["d"].to_numpy(dtype=np.float64)[:, None]
    theta = se_aligned["theta"].to_numpy(dtype=np.float64)[None, :]

    p_obs = resp[avail_subjs].fillna(0.0).to_numpy(dtype=np.float64)
    p_exp = continuous_logistic_4pl(theta, a, b, c, d)
    z_resid = (p_obs - p_exp) / np.sqrt(np.maximum(p_exp * (1.0 - p_exp), var_floor))

    return _run_matrix_svd_audit(
        z_resid,
        item_ids=common_items,
        subject_ids=avail_subjs,
        audit_type="standardized_residual",
        standardize_columns=standardize_columns,
        subject_meta=se_aligned,
        characteristics_df=characteristics_df,
        feature_cols=feature_cols,
        item_group_col=item_group_col,
        n_axes_keep=n_axes_keep,
        n_permutations=n_permutations,
        pa_percentile=pa_percentile,
        random_state=random_state,
        extra_metadata={
            "mean_abs_raw_residual": float(np.mean(np.abs(p_obs - p_exp))),
            "mean_outfit_mse": float(np.mean(z_resid ** 2)),
        },
    )


def audit_dif_dimensionality(
    equated_dif: EquatingResult | pd.DataFrame,
    *,
    subject_meta: pd.DataFrame | None = None,
    characteristics_df: pd.DataFrame | None = None,
    feature_cols: list[str] | None = None,
    item_group_col: str | None = None,
    standardize_columns: bool = False,
    n_axes_keep: int = 5,
    n_permutations: int = 30,
    pa_percentile: float = 95.0,
    random_state: int = 42,
) -> DimensionalityAuditResult:
    """Runs SVD + Horn's Parallel Analysis on a multi-model Mean-Sigma Equated DIF matrix.

    Because :math:`\\Delta \\tilde{b}_{i,m} = \\tilde{b}_{i,m} - \\bar{\\tilde{b}}_i` removes the
    shared 1D consensus difficulty axis across architectures, its significant singular axes
    directly reveal the orthogonal latent specialization dimensions (e.g., *SWIR spectral
    sensitivity* vs. *global ViT spatial/smoke context* in HLS Burn Scars).
    """
    dif_df = equated_dif.equated_dif.copy() if isinstance(equated_dif, EquatingResult) else equated_dif.copy()
    item_ids = [str(i) for i in dif_df.index]
    subject_ids = [str(c) for c in dif_df.columns]

    return _run_matrix_svd_audit(
        dif_df.to_numpy(dtype=np.float64),
        item_ids=item_ids,
        subject_ids=subject_ids,
        audit_type="equated_dif",
        standardize_columns=standardize_columns,
        subject_meta=subject_meta,
        characteristics_df=characteristics_df,
        feature_cols=feature_cols,
        item_group_col=item_group_col,
        n_axes_keep=n_axes_keep,
        n_permutations=n_permutations,
        pa_percentile=pa_percentile,
        random_state=random_state,
        extra_metadata={"dif_rms": float(np.sqrt(np.nanmean(dif_df.to_numpy(dtype=np.float64) ** 2)))},
    )


# =============================================================================
# PUBLICATION FIGURE: SCREE + HORN'S PA & 2D LATENT CAPABILITY BIPLOT
# =============================================================================
def plot_dimensionality_audit(
    audit_res: DimensionalityAuditResult,
    *,
    title: str | None = None,
    paradigm_col: str = "paradigm",
    top_k_arrows: int = 6,
    out_dir: str | Path | None = None,
    stem: str = "fig_mirt_dimensionality_audit",
) -> Any:
    """Renders a publication-grade 1x2 MIRT Dimensionality Audit figure.

    - **Panel (a):** Eigenvalue Scree Plot vs. Horn's Parallel Analysis 95th-percentile null curve.
    - **Panel (b):** 2D Model Latent Specialization Map (Axis 1 vs. Axis 2) overlaid with
      physical covariate direction arrows (from ``audit_res.feature_correlations``).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from irtxai.viz.style import get_group_colors, save_figure, use_publication_style

    scree = audit_res.scree_table
    load_df = audit_res.subject_loadings
    null_col = next((c for c in scree.columns if c.startswith("null_p")), "null_mean_eig")

    with use_publication_style():
        fig, (ax_sc, ax_bi) = plt.subplots(1, 2, figsize=(13.6, 5.1))

        # --- Panel (a): Scree Plot vs. Horn's Parallel Analysis ---
        k_show = min(12, len(scree))
        sc_sub = scree.iloc[:k_show]
        xs = sc_sub["component"].to_numpy(dtype=int)
        obs = sc_sub["eigenvalue"].to_numpy(dtype=float)
        nul = sc_sub[null_col].to_numpy(dtype=float)
        sig = sc_sub["significant_pa"].to_numpy(dtype=bool)

        ax_sc.plot(xs, obs, color="#1f77b4", linewidth=2.1, marker="o", markersize=6.0, label="Observed Eigenvalue")
        ax_sc.plot(xs, nul, color="#d62728", linestyle="--", linewidth=1.8, marker="x", markersize=5.5, label="Horn's PA (95th Pct. Null)")
        ax_sc.fill_between(xs, 0.0, nul, color="#d62728", alpha=0.08)

        for xi, yi, vi, is_s in zip(xs, obs, sc_sub["var_explained_pct"], sig):
            if is_s:
                ax_sc.scatter([xi], [yi], color="#0b6e28", s=64, zorder=5)
                ax_sc.annotate(
                    f"{vi:.1f}%",
                    (xi, yi),
                    textcoords="offset points",
                    xytext=(0, 7),
                    ha="center",
                    fontsize=7.6,
                    fontweight="bold",
                    color="#0b6e28",
                )

        ax_sc.set_xticks(xs)
        ax_sc.set_xlabel("Secondary Latent Component Index")
        ax_sc.set_ylabel("Eigenvalue")
        ax_sc.set_title(
            f"(a) Scree & Parallel Analysis ($K_{{\\mathrm{{sec}}}} = {audit_res.n_significant_axes}$, "
            f"Rec. $K^* = {audit_res.recommended_total_dims}$)",
            fontweight="bold",
        )
        ax_sc.grid(True, linestyle=":", alpha=0.5)
        ax_sc.legend(loc="upper right", frameon=True, fontsize=8.0)

        # --- Panel (b): 2D Latent Capability Biplot (Axis 1 vs. Axis 2) ---
        if "axis_1" in load_df.columns and "axis_2" in load_df.columns:
            x_m = load_df["axis_1"].to_numpy(dtype=float)
            y_m = load_df["axis_2"].to_numpy(dtype=float)
            v1 = float(scree.iloc[0]["var_explained_pct"])
            v2 = float(scree.iloc[1]["var_explained_pct"]) if len(scree) > 1 else 0.0

            ax_bi.axhline(0.0, color="#666666", linestyle=":", linewidth=0.9)
            ax_bi.axvline(0.0, color="#666666", linestyle=":", linewidth=0.9)

            if paradigm_col in load_df.columns and load_df[paradigm_col].notna().any():
                pars = list(dict.fromkeys(load_df[paradigm_col].astype(str).tolist()))
                p_colors = get_group_colors(pars)
                for par in pars:
                    pm = load_df[paradigm_col].astype(str) == par
                    ax_bi.scatter(
                        x_m[pm], y_m[pm], s=68, color=p_colors[par], edgecolor="black",
                        linewidth=0.55, alpha=0.90, label=par, zorder=4,
                    )
                ax_bi.legend(loc="best", frameon=True, fontsize=7.5)
            else:
                ax_bi.scatter(
                    x_m, y_m, s=68, color="#1f77b4", edgecolor="black", linewidth=0.55, alpha=0.90, zorder=4
                )

            # Label models cleanly (for dense 30+ zoos, label extremes + representative models)
            n_mod = len(load_df)
            if n_mod <= 18:
                label_idxs = list(range(n_mod))
            else:
                mag = np.hypot(x_m, y_m)
                label_idxs = sorted(set(np.argsort(-mag)[:14].tolist() + [int(np.argmin(x_m)), int(np.argmax(x_m)), int(np.argmin(y_m)), int(np.argmax(y_m))]))

            for idx_m in label_idxs:
                ax_bi.annotate(
                    str(load_df.iloc[idx_m]["subject_id"]),
                    (x_m[idx_m], y_m[idx_m]),
                    textcoords="offset points",
                    xytext=(4, 4),
                    fontsize=7.3,
                    color="#111111",
                    zorder=6,
                )

            # Overlay top physical covariate loading vectors scaled to the model plot radius
            fc = audit_res.feature_correlations
            if fc is not None and {"axis_1", "axis_2"}.issubset(fc.columns) and top_k_arrows > 0:
                fc_sub = fc[["feature", "axis_1", "axis_2"]].dropna().copy()
                fc_sub["_r"] = np.hypot(fc_sub["axis_1"], fc_sub["axis_2"])
                fc_top = fc_sub.sort_values("_r", ascending=False).head(top_k_arrows)
                max_mod_r = max(float(np.max(np.hypot(x_m, y_m))), 1e-3)
                max_cov_r = max(float(fc_top["_r"].max()), 1e-3) if not fc_top.empty else 1.0
                arrow_scale = 0.78 * max_mod_r / max_cov_r

                for _, r_f in fc_top.iterrows():
                    dx = float(r_f["axis_1"]) * arrow_scale
                    dy = float(r_f["axis_2"]) * arrow_scale
                    ax_bi.annotate(
                        "",
                        xy=(dx, dy),
                        xytext=(0.0, 0.0),
                        arrowprops={"arrowstyle": "->", "color": "#b2182b", "lw": 1.25, "alpha": 0.72},
                        zorder=3,
                    )
                    ax_bi.text(
                        dx * 1.07,
                        dy * 1.07,
                        str(r_f["feature"]),
                        fontsize=7.0,
                        color="#8c1515",
                        ha="center",
                        va="center",
                        style="italic",
                        zorder=5,
                    )

            ax_bi.set_xlabel(f"Latent Axis 1 ({v1:.1f}% Secondary Var.)")
            ax_bi.set_ylabel(f"Latent Axis 2 ({v2:.1f}% Secondary Var.)")
            ax_bi.set_title("(b) 2D Latent Specialization Biplot + Physical Vectors", fontweight="bold")
            ax_bi.grid(True, linestyle=":", alpha=0.45)

        if title:
            fig.suptitle(title, fontweight="bold", y=0.995)
            fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
        else:
            fig.tight_layout()

    if out_dir is not None:
        save_figure(fig, out_dir, stem, close=False)
    return fig
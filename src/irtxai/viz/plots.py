"""Domain-agnostic publication plotting helpers for ``irtxai``.

Every plotting function operates strictly on :class:`CIRTResult` and :class:`EIRTResult`
objects plus declarative :class:`FeatureSchema` metadata — zero hardcoded SAR, optical,
or multispectral column names.

Includes:
  - :func:`plot_learning_dynamics`: Longitudinal trajectories ``(metric, theta, Outfit MSE)``
    OR cross-sectional model-zoo ability ranking & Outfit scatter.
  - :func:`plot_wright_map_and_information`: Item-Person Wright Map (with optional binary
    subgroup stacking) + Fisher Test Information Curve ``I(theta)``.
  - :func:`plot_eirt_layer1_heatmap`: Annotated Spearman rank correlation matrix across
    all 5 equated 4PL parameters.
  - :func:`plot_eirt_layer2_importance`: Out-of-fold CV Permutation Importance bar chart
    with Mean +/- SD error bars and CV/OOB R^2 badge.
  - :func:`plot_eirt_pdp_ice`: Top-K non-monotonic Consensus PDPs & sampled ICE curves.
  - :func:`plot_eirt_layer3_dif_heatmap`: Regime-stratified Equated DIF heatmap with
    automatic Wilcoxon ``*`` / ``**`` markers and dimension separators.

Compatible with Python >= 3.10.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import PartialDependenceDisplay

from irtxai.core.cirt import CIRTResult, compute_fisher_item_information
from irtxai.eirt.engine import EIRTResult, IRT_LAYER1_TARGETS
from irtxai.viz.style import get_group_colors, save_figure, use_publication_style


# =============================================================================
# 1. CIRT LEARNING DYNAMICS (LONGITUDINAL) OR MODEL ZOO RANKING (CROSS-SECTIONAL)
# =============================================================================
def plot_learning_dynamics(
    cirt_result: CIRTResult,
    *,
    metric_col: str | None = None,
    metric_label: str = "External Metric",
    order_col: str = "epoch",
    dashed_groups: set[str] | None = None,
    color_map: dict[str, str] | None = None,
    vertical_marker: float | None = None,
    title: str | None = None,
    out_dir: str | Path | None = None,
    stem: str = "fig_cirt_learning_dynamics",
) -> plt.Figure:
    """Plots longitudinal ``(metric, theta, Outfit MSE)`` or cross-sectional model-zoo rankings."""
    df_ev = cirt_result.subject_evals.copy()
    dashed = dashed_groups or set()

    with use_publication_style():
        if cirt_result.config.pool_mode == "cross-sectional" or order_col not in df_ev.columns:
            # Cross-sectional Model Zoo view: (a) Ranked Latent Ability theta, (b) Ability vs. Outfit MSE
            df_sorted = df_ev.sort_values("theta", ascending=True).reset_index(drop=True)
            subj_col = "subject_id" if "subject_id" in df_sorted.columns else df_sorted.columns[0]
            fig_h = max(4.2, 0.24 * len(df_sorted) + 1.4)
            fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13.2, fig_h))

            y_pos = np.arange(len(df_sorted))
            ax_a.barh(y_pos, df_sorted["theta"].to_numpy(dtype=float), color="#1f77b4", alpha=0.86, edgecolor="#222222", linewidth=0.4)
            ax_a.axvline(0.0, color="#444444", linestyle=":", linewidth=1.0)
            ax_a.set_yticks(y_pos)
            ax_a.set_yticklabels(df_sorted[subj_col].astype(str), fontsize=8.0)
            ax_a.set_xlabel(r"Latent Ability ($\theta$)")
            ax_a.set_title(r"(a) Model Zoo Latent Ability Ranking ($\theta$)", fontweight="bold")
            ax_a.grid(True, axis="x", linestyle=":", alpha=0.5)

            ax_b.scatter(
                df_sorted["theta"].to_numpy(dtype=float),
                df_sorted["outfit_mse"].to_numpy(dtype=float),
                s=44,
                color="#d62728",
                alpha=0.85,
                edgecolor="black",
                linewidth=0.4,
            )
            ax_b.set_yscale("log")
            ax_b.set_xlabel(r"Latent Ability ($\theta$)")
            ax_b.set_ylabel("Person-Fit Outfit MSE (Log)")
            ax_b.set_title("(b) Calibration Stability: Ability vs. Outfit MSE", fontweight="bold")
            ax_b.grid(True, linestyle=":", alpha=0.5)

            if title:
                fig.suptitle(title, fontweight="bold")
            fig.tight_layout()
        else:
            groups = list(cirt_result.item_params.keys())
            colors = get_group_colors(groups, color_map)
            has_metric = metric_col is not None and metric_col in df_ev.columns and df_ev[metric_col].notna().any()
            n_panels = 3 if has_metric else 2
            fig, axes = plt.subplots(1, n_panels, figsize=(5.2 * n_panels, 4.2))
            axes_arr = np.atleast_1d(axes)

            idx_th = 1 if has_metric else 0
            idx_out = 2 if has_metric else 1

            for grp in groups:
                sub = df_ev[df_ev["group"] == grp].sort_values(order_col)
                if sub.empty:
                    continue
                x_v = sub[order_col].to_numpy(dtype=float)
                ls = "--" if grp in dashed else "-"
                col = colors[grp]
                if has_metric:
                    axes_arr[0].plot(x_v, sub[metric_col].to_numpy(dtype=float), color=col, linestyle=ls, linewidth=1.8, label=grp)
                axes_arr[idx_th].plot(x_v, sub["theta"].to_numpy(dtype=float), color=col, linestyle=ls, linewidth=1.8, label=grp)
                axes_arr[idx_out].plot(x_v, sub["outfit_mse"].to_numpy(dtype=float), color=col, linestyle=ls, linewidth=1.8, label=grp)

            if has_metric:
                axes_arr[0].set_title(f"(a) {metric_label}", fontweight="bold")
                axes_arr[0].set_ylabel(metric_label)
                axes_arr[idx_th].set_title(r"(b) Anchored Global Ability $\theta(t)$", fontweight="bold")
                axes_arr[idx_out].set_title(r"(c) Person-Fit Outfit MSE$(t)$", fontweight="bold")
            else:
                axes_arr[idx_th].set_title(r"(a) Anchored Global Ability $\theta(t)$", fontweight="bold")
                axes_arr[idx_out].set_title(r"(b) Person-Fit Outfit MSE$(t)$", fontweight="bold")

            axes_arr[idx_th].set_ylabel(r"Latent Ability ($\theta$)")
            axes_arr[idx_out].set_ylabel("Outfit MSE (Log)")
            axes_arr[idx_out].set_yscale("log")

            for ax in axes_arr:
                if vertical_marker is not None:
                    ax.axvline(vertical_marker, color="#555555", linestyle="-.", alpha=0.5, linewidth=0.9)
                ax.set_xlabel(order_col.replace("_", " ").title())
                ax.grid(True, linestyle=":", alpha=0.5)
            axes_arr[0].legend(loc="best", ncol=2, frameon=True, fontsize=7.6)

            if title:
                fig.suptitle(title, fontweight="bold")
            fig.tight_layout()

    if out_dir is not None:
        save_figure(fig, out_dir, stem, close=False)
    return fig


# =============================================================================
# 2. ITEM-PERSON WRIGHT MAP & FISHER TEST INFORMATION CURVE
# =============================================================================
def plot_wright_map_and_information(
    cirt_result: CIRTResult,
    *,
    eval_split: str | None = "test",
    subgroup_series: pd.Series | None = None,
    subgroup_labels: tuple[str, str] = ("Subgroup 0", "Subgroup 1"),
    dashed_groups: set[str] | None = None,
    color_map: dict[str, str] | None = None,
    title: str | None = None,
    out_dir: str | Path | None = None,
    stem: str = "fig_cirt_wright_map_and_info",
) -> plt.Figure:
    """Plots a 1x2 Item-Person Wright Map alongside Fisher Test Information Curves ``I(theta)``."""
    groups = list(cirt_result.item_params.keys())
    colors = get_group_colors(groups, color_map)
    dashed = dashed_groups or set()

    df_cons = cirt_result.consensus_items.copy()
    if eval_split is not None and "split" in df_cons.columns:
        sp_mask = df_cons["split"].astype(str).str.lower() == eval_split.lower()
        if sp_mask.any():
            df_cons = df_cons.loc[sp_mask].reset_index(drop=True)

    b_raw = df_cons["consensus_b_raw"].dropna().to_numpy(dtype=float)
    df_ev = cirt_result.subject_evals
    all_th = df_ev["theta"].dropna().to_numpy(dtype=float)

    x_lo = float(min(np.percentile(b_raw, 0.5), np.percentile(all_th, 1)) - 0.3)
    x_hi = float(max(np.percentile(b_raw, 99.5), np.max(all_th)) + 0.4)

    with use_publication_style():
        fig, (ax_w, ax_i) = plt.subplots(1, 2, figsize=(12.6, 4.3))
        bins = np.linspace(x_lo, x_hi, 34)
        centers = 0.5 * (bins[:-1] + bins[1:])
        bw = bins[1] - bins[0]

        if subgroup_series is not None:
            aligned_sg = subgroup_series.reindex(df_cons["item_id"].astype(str)).fillna(0).to_numpy(dtype=float)
            m1 = aligned_sg >= 0.5
            c0, _ = np.histogram(df_cons.loc[~m1, "consensus_b_raw"].dropna().to_numpy(dtype=float), bins=bins)
            c1, _ = np.histogram(df_cons.loc[m1, "consensus_b_raw"].dropna().to_numpy(dtype=float), bins=bins)
            ax_w.bar(centers, c0, width=bw * 0.9, color="#6baed6", alpha=0.84, label=subgroup_labels[0])
            ax_w.bar(centers, c1, bottom=c0, width=bw * 0.9, color="#fb6a4a", alpha=0.84, label=subgroup_labels[1])
            max_cnt = float(np.max(c0 + c1)) if len(c0) > 0 else 1.0
        else:
            c_all, _ = np.histogram(b_raw, bins=bins)
            ax_w.bar(centers, c_all, width=bw * 0.9, color="#6baed6", alpha=0.84, label="Evaluation Items")
            max_cnt = float(np.max(c_all)) if len(c_all) > 0 else 1.0

        rng = np.random.default_rng(42)
        pk_thetas: list[float] = []
        if cirt_result.config.pool_mode == "cross-sectional":
            for th_v in all_th:
                pk_thetas.append(float(th_v))
                ax_w.scatter(
                    float(th_v),
                    float(rng.uniform(0.92 * max_cnt, 1.06 * max_cnt)),
                    s=36,
                    color="#d62728",
                    edgecolor="black",
                    linewidth=0.45,
                    zorder=5,
                )
        else:
            for grp in groups:
                pk = float(df_ev.loc[df_ev["group"] == grp, "theta"].max())
                pk_thetas.append(pk)
                mk = "^" if grp in dashed else "o"
                ax_w.scatter(
                    pk,
                    float(rng.uniform(0.92 * max_cnt, 1.06 * max_cnt)),
                    s=44,
                    color=colors[grp],
                    marker=mk,
                    edgecolor="black",
                    linewidth=0.5,
                    label=grp,
                    zorder=5,
                )

        ax_w.set_xlim(x_lo, x_hi)
        ax_w.set_ylim(0.0, 1.18 * max(max_cnt, 1.0))
        ax_w.set_xlabel(r"Global Logit Scale ($b_i$ & $\theta$)")
        ax_w.set_ylabel("Evaluation Item Count")
        ax_w.set_title("(a) Item-Person Wright Map", fontweight="bold")
        ax_w.grid(True, axis="x", linestyle=":", alpha=0.5)
        ax_w.legend(loc="upper right", frameon=True, fontsize=7.4) if subgroup_series is not None else None

        # Panel (b): Fisher Test Information Curves
        th_grid = np.linspace(x_lo, x_hi, 240)
        if pk_thetas:
            ax_i.axvspan(min(pk_thetas), max(pk_thetas), color="#d9d9d9", alpha=0.45, label=r"Model $\theta$ Span")

        for grp in groups:
            df_p = cirt_result.item_params[grp]
            if eval_split is not None and "split" in df_p.columns:
                sp_m = df_p["split"].astype(str).str.lower() == eval_split.lower()
                if sp_m.any():
                    df_p = df_p.loc[sp_m]
            info_mat = compute_fisher_item_information(
                th_grid,
                df_p["a"].to_numpy(dtype=float),
                df_p["b"].to_numpy(dtype=float),
                df_p["c"].to_numpy(dtype=float),
                df_p["d"].to_numpy(dtype=float),
            )
            ls = "--" if grp in dashed else "-"
            ax_i.plot(th_grid, np.sum(info_mat, axis=0), color=colors[grp], linestyle=ls, linewidth=1.9, label=grp)

        ax_i.set_xlim(x_lo, x_hi)
        ax_i.set_ylim(bottom=0.0)
        ax_i.set_xlabel(r"Global Logit Ability ($\theta$)")
        ax_i.set_ylabel(r"Fisher Test Information $I(\theta)$")
        ax_i.set_title(r"(b) Test Information Curve $I(\theta)$", fontweight="bold")
        ax_i.grid(True, linestyle=":", alpha=0.5)

        # Place shared model legend cleanly above both panels so it never covers histogram bars
        if len(groups) > 6:
            # Keep only subgroup bars in ax_w's corner legend when many models are plotted

            if subgroup_series is not None:
                h_bar, l_bar = ax_w.get_legend_handles_labels()
                ax_w.legend(h_bar[:2], l_bar[:2], loc="upper left", frameon=True, fontsize=7.5)
            h_i, l_i = ax_i.get_legend_handles_labels()
            n_cols_leg = min(7, max(4, int(np.ceil(len(l_i) / 2))))
            n_rows_leg = int(np.ceil(len(l_i) / n_cols_leg))
            top_rect = max(0.76, 0.92 - 0.045 * n_rows_leg)
            fig.legend(
                h_i,
                l_i,
                loc = "upper center",
                bbox_to_anchor = (0.5, 0.945 if title else 0.99),
                ncol = n_cols_leg,
                frameon = True,
                fontsize = 7.3,
            )

            if title:
                fig.suptitle(title, fontweight="bold", y=0.992)
            fig.tight_layout(rect=[0.0, 0.0, 1.0, top_rect])
        else:
            ax_i.legend(loc="upper left", ncol=2, frameon=True, fontsize=7.4)
            if title:
                fig.suptitle(title, fontweight="bold")
            fig.tight_layout()

    if out_dir is not None:
        save_figure(fig, out_dir, stem, close=False)
    return fig


# =============================================================================
# 3. EIRT LAYER 1 SPEARMAN CORRELATION HEATMAP
# =============================================================================
def plot_eirt_layer1_heatmap(
    eirt_result: EIRTResult,
    *,
    title: str | None = None,
    out_dir: str | Path | None = None,
    stem: str = "fig_eirt_layer1_correlations",
) -> plt.Figure:
    """Plots an annotated Spearman correlation heatmap across all 5 equated 4PL parameters."""
    df_fmt = eirt_result.layer1_correlations
    df_rho = eirt_result.layer1_rho
    if df_fmt.empty or df_rho.empty:
        raise ValueError("EIRTResult contains no Layer 1 correlations to plot.")

    # Drop completely empty columns (e.g., c=0 in 3PL-Upper or dif_b_std in single-group zoos)
    active_cols = [c for c in IRT_LAYER1_TARGETS if c in df_rho.columns and df_rho[c].notna().any()]
    col_pretty = {
        "consensus_b_equated": r"Diff. $\bar{\tilde{b}}_i$",
        "consensus_a_equated": r"Discrim. $\bar{\tilde{a}}_i$",
        "consensus_c": r"Floor $c_i$",
        "consensus_d": r"Ceiling $d_i$",
        "dif_b_std": r"DIF Std $\sigma(\tilde{b}_i)$",
    }

    mat = df_rho[active_cols].to_numpy(dtype=float)
    labels = df_fmt["label"].tolist()

    with use_publication_style():
        fig, ax = plt.subplots(figsize=(2.0 + 1.45 * len(active_cols), max(5.2, 0.29 * len(labels) + 1.5)))
        im = ax.imshow(mat, cmap="RdBu_r", vmin=-0.75, vmax=0.75, aspect="auto")
        ax.set_xticks(np.arange(len(active_cols)))
        ax.set_xticklabels([col_pretty.get(c, c) for c in active_cols], fontweight="bold")
        ax.set_yticks(np.arange(len(labels)))
        ax.set_yticklabels(labels, fontsize=8.2)

        for ri in range(mat.shape[0]):
            for ci, col in enumerate(active_cols):
                v = mat[ri, ci]
                if np.isfinite(v):
                    txt = str(df_fmt.iloc[ri][col])
                    tc = "white" if abs(v) > 0.42 else "#111111"
                    ax.text(ci, ri, txt, ha="center", va="center", color=tc, fontsize=7.5, fontweight="bold")

        fig.colorbar(im, ax=ax, fraction=0.036, pad=0.025).set_label(r"Spearman Rank Correlation ($\rho$)")
        ax.set_title(
            title or f"Layer 1 EIRT ({eirt_result.schema.name}): Feature Correlations with 4PL Parameters",
            fontweight="bold",
            pad=10,
        )
        fig.tight_layout()

    if out_dir is not None:
        save_figure(fig, out_dir, stem, close=False)
    return fig


# =============================================================================
# 4. EIRT LAYER 2 PERMUTATION IMPORTANCE & CONSENSUS PDP/ICE
# =============================================================================
def plot_eirt_layer2_importance(
    eirt_result: EIRTResult,
    *,
    top_k: int = 12,
    title: str | None = None,
    out_dir: str | Path | None = None,
    stem: str = "fig_eirt_layer2_importance",
) -> plt.Figure:
    """Plots top-K out-of-fold CV Permutation Importance with +/- SD error bars."""
    df_imp = eirt_result.layer2_importance.head(top_k).iloc[::-1].reset_index(drop=True)
    if df_imp.empty:
        raise ValueError("EIRTResult contains no Layer 2 feature importances.")

    with use_publication_style():
        fig, ax = plt.subplots(figsize=(8.4, max(3.8, 0.34 * len(df_imp) + 1.2)))
        y_pos = np.arange(len(df_imp))
        ax.barh(
            y_pos,
            df_imp["cv_perm_importance_mean"].to_numpy(dtype=float),
            xerr=df_imp["cv_perm_importance_sd"].to_numpy(dtype=float),
            color="#2b8cbe",
            alpha=0.88,
            edgecolor="#1b3a4b",
            linewidth=0.5,
            capsize=2.5,
        )
        ax.set_yticks(y_pos)
        ax.set_yticklabels(df_imp["label"].tolist(), fontsize=8.5)
        ax.set_xlabel(r"Out-of-Fold Permutation Importance ($\Delta R^2$, Mean $\pm$ SD)")
        ax.grid(True, axis="x", linestyle=":", alpha=0.5)
        ax.set_title(
            title
            or (
                f"Layer 2 EIRT ({eirt_result.schema.name}): Top Physical Difficulty Drivers\n"
                f"({eirt_result.config.n_cv_folds}-Fold CV $R^2={eirt_result.cv_r2:.3f}$, "
                f"OOB $R^2={eirt_result.oob_r2:.3f}$, $n={eirt_result.n_layer2_items:,}$)"
            ),
            fontweight="bold",
            pad=8,
        )
        fig.tight_layout()

    if out_dir is not None:
        save_figure(fig, out_dir, stem, close=False)
    return fig


def plot_eirt_pdp_ice(
    eirt_result: EIRTResult,
    *,
    top_k: int = 8,
    n_cols: int = 4,
    n_ice_samples: int = 160,
    title: str | None = None,
    out_dir: str | Path | None = None,
    stem: str = "fig_eirt_consensus_pdp_ice",
) -> plt.Figure:
    """Plots non-monotonic Consensus PDPs & sampled ICE curves for top continuous drivers."""
    if eirt_result.rf_model is None or eirt_result.layer2_importance.empty:
        raise ValueError("EIRTResult does not contain a fitted Layer 2 Random Forest model.")

    binary_set = eirt_result.schema.binary_features()
    label_map = eirt_result.schema.label_map()
    cont_feats = [
        f for f in eirt_result.layer2_importance["feature"].tolist() if f not in binary_set
    ][:top_k]
    if not cont_feats:
        raise ValueError("No continuous Layer 2 features available for PDP/ICE plotting.")

    X_all = eirt_result.merged_items[eirt_result.layer2_features_used].apply(pd.to_numeric, errors="coerce").dropna()
    rng = np.random.default_rng(eirt_result.config.random_state)
    sample_idx = rng.choice(len(X_all), size=min(n_ice_samples, len(X_all)), replace=False)
    X_plot = X_all.iloc[sample_idx].reset_index(drop=True)

    n_rows = int(np.ceil(len(cont_feats) / n_cols))
    with use_publication_style():
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.9 * n_cols, 3.6 * n_rows), sharey=True)
        axes_flat = np.atleast_1d(axes).ravel()

        imp_lookup = dict(zip(eirt_result.layer2_importance["feature"], eirt_result.layer2_importance["cv_perm_importance_mean"]))
        for idx_f, feat in enumerate(cont_feats):
            ax = axes_flat[idx_f]
            PartialDependenceDisplay.from_estimator(
                eirt_result.rf_model,
                X_plot,
                [feat],
                kind="both",
                grid_resolution=45,
                percentiles=(0.02, 0.98),
                ax=ax,
                ice_lines_kw={"color": "#9ebcda", "alpha": 0.14, "linewidth": 0.55},
                pd_line_kw={"color": "#d62728", "linewidth": 2.4},
            )
            ax.set_title(f"{label_map.get(feat, feat)}\n(Perm. Imp. = {imp_lookup.get(feat, 0.0):.3f})", fontsize=8.8, fontweight="bold", pad=5)
            ax.set_xlabel("")
            ax.set_ylabel(r"Predicted Difficulty ($\bar{\tilde{b}}_i$)" if idx_f % n_cols == 0 else "")
            ax.grid(True, linestyle=":", alpha=0.5)

        for ex_ax in axes_flat[len(cont_feats):]:
            ex_ax.set_visible(False)

        fig.suptitle(
            title or f"Non-Monotonic EIRT ({eirt_result.schema.name}): Consensus PDPs & ICE Curves (CV $R^2={eirt_result.cv_r2:.2f}$)",
            fontweight="bold",
            y=0.99,
        )
        fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94], h_pad=1.6, w_pad=0.8)

    if out_dir is not None:
        save_figure(fig, out_dir, stem, close=False)
    return fig


# =============================================================================
# 5. EIRT LAYER 3 REGIME-STRATIFIED EQUATED DIF HEATMAP
# =============================================================================
def plot_eirt_layer3_dif_heatmap(
    eirt_result: EIRTResult,
    *,
    split_before_group: str | None = None,
    title: str | None = None,
    out_dir: str | Path | None = None,
    stem: str = "fig_eirt_layer3_regime_dif",
) -> plt.Figure:
    """Plots the Layer 3 regime-stratified Equated DIF heatmap with Wilcoxon ``*`` / ``**`` markers."""
    df_dif = eirt_result.layer3_regime_dif
    df_p = eirt_result.layer3_regime_pvals
    dif_cols = eirt_result.layer3_dif_columns
    if df_dif.empty or len(dif_cols) < 2:
        raise ValueError("Layer 3 DIF heatmap requires >= 2 equated groups and non-empty regime bins.")

    mat = df_dif[dif_cols].to_numpy(dtype=float)
    pmat = df_p[dif_cols].to_numpy(dtype=float) if not df_p.empty else np.ones_like(mat)
    vmax = float(max(0.08, np.nanpercentile(np.abs(mat), 96)))

    with use_publication_style():
        fig, ax = plt.subplots(figsize=(3.4 + 1.15 * len(dif_cols), max(5.2, 0.30 * len(df_dif) + 1.6)))
        im = ax.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")

        ax.set_xticks(np.arange(len(dif_cols)))
        ax.set_xticklabels(dif_cols, fontweight="bold", rotation=18 if len(dif_cols) > 6 else 0, ha="right" if len(dif_cols) > 6 else "center")
        ax.set_yticks(np.arange(len(df_dif)))
        ax.set_yticklabels(
            [f"{r['regime_bin']}  (n={int(r['n']):,}, b={float(r['consensus_b']):+.2f})" for _, r in df_dif.iterrows()],
            fontsize=8.0,
        )

        if split_before_group is not None and split_before_group in dif_cols:
            split_idx = dif_cols.index(split_before_group)
            if split_idx > 0:
                ax.axvline(split_idx - 0.5, color="black", linestyle="--", linewidth=1.7)

        prev_dim = None
        for ri, row in df_dif.iterrows():
            if prev_dim is not None and row["dimension"] != prev_dim:
                ax.axhline(ri - 0.5, color="#222222", linewidth=1.1)
            prev_dim = row["dimension"]
            for ci in range(len(dif_cols)):
                v = mat[ri, ci]
                pv = pmat[ri, ci]
                if np.isfinite(v):
                    st = "**" if pv < 0.001 else ("*" if pv < 0.05 else "")
                    tc = "white" if abs(v) > 0.56 * vmax else "#111111"
                    ax.text(ci, ri, f"{v:+.3f}{st}", ha="center", va="center", color=tc, fontsize=7.4, fontweight="bold")

        fig.colorbar(im, ax=ax, fraction=0.035, pad=0.025).set_label(
            r"Mean Equated DIF ($\Delta \tilde{b}_{i,m}$; Blue = Strength, Red = Vulnerability)"
        )
        ax.set_title(
            title or f"Layer 3 Regime-Stratified Equated DIF ({eirt_result.schema.name}; Wilcoxon * p<0.05, ** p<0.001)",
            fontweight="bold",
            pad=11,
        )
        fig.tight_layout()

    if out_dir is not None:
        save_figure(fig, out_dir, stem, close=False)
    return fig
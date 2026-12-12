import os
import warnings
from glob import glob
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from scipy.stats import friedmanchisquare, pearsonr, spearmanr, wilcoxon
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import PartialDependenceDisplay, partial_dependence, permutation_importance
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold

from irtxai.globals import ARCHITECTURES, DATASETS, DEFAULT_PLOT_PARAMS, PRETTY_FEATURE_LABELS, DEFAULT_FAMILY_ORDER, DEFAULT_FAMILY_COLORS
from irtxai.utils import load_with_id, parse_family_and_scale, extract_epoch_num, resolve_arch_info, _model_sort_key, _FAM_RANK

load_dotenv()
warnings.filterwarnings("ignore")
plt.rcParams.update(DEFAULT_PLOT_PARAMS)  # ty: ignore[no-matching-overload]

OUTPUT_DIR: Path = Path.cwd() / os.getenv("OUTPUT_DIR", "OUTPUT")
DATA_DIR: Path = Path.cwd() / os.getenv("DATA_DIR", "data")
DEFAULT_ANALYZE = [k for k in DATASETS.keys()]


def _ensure_derived_physical_features(df_chars: pd.DataFrame) -> pd.DataFrame:
    """
    Ensures clean non-negative `nearest_neighbor_px_clean` (replacing `-1.0` isolated sentinel values
    with each image's diagonal length so Random Forests & PDPs never confuse isolated ships with
    densely packed ships), and "is_inshore" location indicator.
    """
    df = df_chars.copy()

    if "nearest_neighbor_px" in df.columns:
        if "image_w" in df.columns and "image_h" in df.columns:
            img_diag = np.hypot(df["image_w"].astype(float), df["image_h"].astype(float))
        else:
            img_diag = pd.Series(800.0 * np.sqrt(2.0), index=df.index)
        nnd = df["nearest_neighbor_px"].astype(float)
        df["nearest_neighbor_px_clean"] = np.where(nnd < 0, img_diag, nnd)

    if "location_type" in df.columns:
        df["is_inshore"] = (df["location_type"].astype(str).str.lower() == "inshore").astype(float)
    return df


def _save_fig_dual(fig: plt.Figure, out_dir: Path, stem: str):
    """Saves both 300 DPI PNG and Vector PDF."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.pdf", format="pdf", bbox_inches="tight")
    plt.close(fig)


def run_nonmonotonic_consensus_eirt(
    df_test: pd.DataFrame,
    family_dif_df: pd.DataFrame,
    out_dir: Path,
    analyze: str,
) -> tuple[list[str], pd.DataFrame]:
    """
    Layer 2: Non-Monotonic Explanatory IRT using a 5-fold cross-validated Random Forest
    on a curated, physically orthogonal set of SAR descriptors (pruning redundant collinear
    twins such as bg_enl, target_peak_to_mean, hull_solidity, and rel_area_frac).
    Exports:
      - Out-of-fold CV Permutation Importance CSV
      - Consensus Difficulty PDP + Sampled ICE Grid (fixed top-margin spacing)
      - Overlaid 6-Family Non-Monotonic DIF PDP Grid
    """
    md_lines: list[str] = []
    fig_dir = out_dir / "EIRT"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Curated, physically orthogonal feature set (redundant/low-signal twins pruned for parsimony)
    preferred_features = [
        "seg_area",
        "yolo_input_area",
        "bbox_fill_ratio",
        "rotated_bbox_aspect",
        "obliqueness_sin2phi",
        "seg_CNR",
        "bbox_bg_variance",
        "bg_cv",
        "bg_p95_to_target_mean",
        "seg_variance",
        "target_cv",
        "sidelobe_cross_ratio",
        "local_crowding_index" if "local_crowding_index" in df_test.columns else "nearest_neighbor_px_clean",
        "max_neighbor_iou",
        "dist_to_edge_px",
        "is_inshore",
    ]
    raw_avail_feats = [f for f in preferred_features if f in df_test.columns and df_test[f].notna().sum() > 20]

    # Guard against exact/near-exact rank duplication (e.g. yolo_input_area == seg_area on fixed 800x800 HRSID tiles)
    avail_feats: list[str] = []
    for f in raw_avail_feats:
        if df_test[f].std() <= 1e-8:
            continue
        is_duplicate = False
        for kept in avail_feats:
            pair = df_test[[f, kept]].dropna()
            if len(pair) > 20:
                rho_pair, _ = spearmanr(pair[f], pair[kept])
                if pd.notna(rho_pair) and abs(float(rho_pair)) >= 0.99:
                    is_duplicate = True
                    break
        if not is_duplicate:
            avail_feats.append(f)

    if len(avail_feats) < 3:
        return md_lines, pd.DataFrame()

    df_model = df_test.dropna(subset=avail_feats + ["Consensus_Equated_b"]).copy().reset_index(drop=True)
    X = df_model[avail_feats].astype(float)
    y = df_model["Consensus_Equated_b"].to_numpy(dtype=float)

    # 1. Leak-Free 5-Fold Cross-Validation for Out-of-Fold R^2 & Held-Out Permutation Importance
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_preds = np.zeros_like(y)
    fold_perm_means = []

    for train_idx, val_idx in kf.split(X):
        rf_fold = RandomForestRegressor(
            n_estimators=400, min_samples_leaf=5, max_features="sqrt", random_state=42, n_jobs=-1
        )
        rf_fold.fit(X.iloc[train_idx], y[train_idx])
        oof_preds[val_idx] = rf_fold.predict(X.iloc[val_idx])
        perm = permutation_importance(
            rf_fold, X.iloc[val_idx], y[val_idx], n_repeats=15, random_state=42, n_jobs=-1
        )
        fold_perm_means.append(perm.importances_mean)

    cv_r2 = float(r2_score(y, oof_preds))
    perm_mat = np.vstack(fold_perm_means)  # shape (5, n_feats)
    perm_mean = np.mean(perm_mat, axis=0)
    perm_sd = np.std(perm_mat, axis=0)

    # Fit full consensus Random Forest for PDP / ICE curves (with OOB R^2 check)
    rf_full = RandomForestRegressor(
        n_estimators=600, min_samples_leaf=5, max_features="sqrt", oob_score=True, random_state=42, n_jobs=-1
    )
    rf_full.fit(X, y)
    oob_r2 = float(rf_full.oob_score_)

    df_imp = pd.DataFrame({
        "Physical_Feature": avail_feats,
        "Label": [PRETTY_FEATURE_LABELS.get(f, f) for f in avail_feats],
        "CV_Perm_Importance_Mean": np.round(perm_mean, 4),
        "CV_Perm_Importance_SD": np.round(perm_sd, 4),
        "RF_Impurity_Importance": np.round(rf_full.feature_importances_, 4),
    }).sort_values("CV_Perm_Importance_Mean", ascending=False).reset_index(drop=True)
    df_imp.to_csv(fig_dir / f"eirt_permutation_importance_{analyze.lower()}.csv", index=False)

    md_lines.append("## 6. Non-Monotonic Explanatory IRT: Pruned Consensus Random Forest & Permutation Importance")
    md_lines.append(
        f"*Model Fit on Unseen Test Split ($n={len(df_model)}$ targets, {len(avail_feats)} orthogonal features): "
        f"5-Fold Cross-Validated $R^2 = {cv_r2:.3f}$ ({100.0 * cv_r2:.1f}% of variance explained), "
        f"Out-of-Bag $R^2 = {oob_r2:.3f}$.*"
    )
    md_lines.append(
        df_imp[
            ["Physical_Feature", "CV_Perm_Importance_Mean", "CV_Perm_Importance_SD", "RF_Impurity_Importance"]
        ].to_markdown(index=False)
    )
    md_lines.append("")

    # 2. Plot Publication-Grade Consensus PDP + Sampled ICE Grid (Top 12 Continuous Features)
    cont_feats = [f for f in df_imp["Physical_Feature"].tolist() if f != "is_inshore"][:12]
    if cont_feats:
        n_cols = 4
        n_rows = int(np.ceil(len(cont_feats) / n_cols))
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15.6, 3.95 * n_rows), sharey=True)
        axes_flat = np.atleast_1d(axes).ravel()

        # Sample up to 180 representative ICE curves so high-n HRSID renders crisply without ink saturation
        rng = np.random.default_rng(42)
        if len(X) > 180:
            ice_idx = rng.choice(len(X), size=180, replace=False)
            X_plot = X.iloc[ice_idx].reset_index(drop=True)
        else:
            X_plot = X

        for idx_f, feat in enumerate(cont_feats):
            ax = axes_flat[idx_f]
            PartialDependenceDisplay.from_estimator(
                rf_full,
                X_plot,
                [feat],
                kind="both",
                grid_resolution=60,
                percentiles=(0.02, 0.98),
                ax=ax,
                ice_lines_kw={"color": "#9ebcda", "alpha": 0.14, "linewidth": 0.55},
                pd_line_kw={"color": "#d62728", "linewidth": 2.8},
            )
            imp_val = float(df_imp.loc[df_imp["Physical_Feature"] == feat, "CV_Perm_Importance_Mean"].iloc[0])
            ax.set_title(
                f"{PRETTY_FEATURE_LABELS.get(feat, feat)}\n(Perm. Imp. = {imp_val:.3f})",
                fontsize=9.6,
                fontweight="bold",
                pad=7,
            )
            ax.set_xlabel("")
            if idx_f % n_cols == 0:
                ax.set_ylabel(r"Predicted Difficulty ($\tilde{b}_i$)")
            else:
                ax.set_ylabel("")
            ax.grid(True, linestyle=":", alpha=0.55)

        for idx_extra in range(len(cont_feats), len(axes_flat)):
            axes_flat[idx_extra].set_visible(False)

        fig.suptitle(
            f"Non-Monotonic Explanatory IRT: Consensus Difficulty PDPs & ICE Curves "
            f"({analyze} Test Split, CV $R^2={cv_r2:.2f}$)",
            fontsize=12.5,
            fontweight="bold",
            y=0.988,
        )
        # Generous top rect margin & h_pad prevent Row-1 two-line titles from touching suptitle
        fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.935], h_pad=2.1, w_pad=0.9)
        _save_fig_dual(fig, fig_dir, f"eirt_consensus_pdp_ice_{analyze.lower()}")

    # 3. Overlaid 6-Family Non-Monotonic DIF PDPs (Top 9 physically distinct features, exposing U-shapes)
    avail_families = [f for f in DEFAULT_FAMILY_ORDER if f in family_dif_df.columns]
    dif_pdp_candidates = [
        "seg_area",
        "yolo_input_area",
        "local_crowding_index" if "local_crowding_index" in avail_feats else "nearest_neighbor_px_clean",
        "seg_CNR",
        "bg_p95_to_target_mean",
        "bg_cv",
        "bbox_fill_ratio",
        "target_cv",
        "rotated_bbox_aspect",
        "sidelobe_cross_ratio",
        "obliqueness_sin2phi",
        "bbox_bg_variance",
    ]
    dif_pdp_feats = [f for f in dif_pdp_candidates if f in avail_feats][:9]

    if len(avail_families) >= 2 and len(dif_pdp_feats) >= 2:
        df_fam_merged = pd.merge(
            df_model[["id"] + avail_feats],
            family_dif_df[avail_families],
            left_on="id",
            right_index=True,
            how="inner",
        )
        X_fam = df_fam_merged[avail_feats].astype(float)

        n_cols_f = 3
        n_rows_f = int(np.ceil(len(dif_pdp_feats) / n_cols_f))
        fig, axes = plt.subplots(n_rows_f, n_cols_f, figsize=(14.6, 3.95 * n_rows_f), sharey=True)
        axes_flat = np.atleast_1d(axes).ravel()

        rf_by_fam: dict[str, RandomForestRegressor] = {}
        for fam in avail_families:
            y_fam = df_fam_merged[fam].to_numpy(dtype=float)
            rf_f = RandomForestRegressor(
                n_estimators=300, min_samples_leaf=8, max_features="sqrt", random_state=42, n_jobs=-1
            )
            rf_f.fit(X_fam, y_fam)
            rf_by_fam[fam] = rf_f

        for ax_i, feat in enumerate(dif_pdp_feats):
            ax = axes_flat[ax_i]
            ax.axhline(0.0, color="black", linestyle=":", linewidth=1.1, alpha=0.8)

            for fam in avail_families:
                pd_f = partial_dependence(
                    rf_by_fam[fam], X_fam, features=[feat], percentiles=(0.02, 0.98), grid_resolution=50, kind="average"
                )
                gx = pd_f.get("grid_values", pd_f.get("values"))[0]
                gy = pd_f["average"][0]
                ls = "--" if fam in ["YOLOv10", "YOLO26"] else "-"
                lw = 2.4 if fam in ["YOLO11", "YOLO26", "YOLOv10"] else 1.8
                ax.plot(gx, gy, color=DEFAULT_FAMILY_COLORS.get(fam, "#333333"), linestyle=ls, linewidth=lw, label=fam)

            ax.set_xlabel(PRETTY_FEATURE_LABELS.get(feat, feat))
            ax.grid(True, linestyle=":", alpha=0.55)
            if ax_i % n_cols_f == 0:
                ax.set_ylabel(r"Family Equated DIF ($\Delta \tilde{b}_{\mathrm{family}}$)")
            if ax_i == 0:
                ax.legend(loc="best", ncol=2, frameon=True)

        for extra_ax in axes_flat[len(dif_pdp_feats):]:
            extra_ax.set_visible(False)

        fig.suptitle(
            f"Non-Monotonic Generational DIF Profiles Across Physical Regimes "
            f"({analyze} Test Split; Negative = Relative Strength)",
            fontsize=12.2,
            fontweight="bold",
            y=0.988,
        )
        fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94], h_pad=1.8, w_pad=0.9)
        _save_fig_dual(fig, fig_dir, f"eirt_family_dif_pdps_{analyze.lower()}")

    return md_lines, df_imp


def build_physics_regime_groups(df_reg: pd.DataFrame) -> list[tuple[str, list[tuple[str, pd.Series]]]]:
    """
    Constructs the standardized SAR-physics and YOLO FPN-stride discrete regime bins used by
    both Family-level and individual 31-Model regime-stratified DIF analyses.
    """
    regime_groups: list[tuple[str, list[tuple[str, pd.Series]]]] = []

    if "seg_area" in df_reg.columns:
        area = df_reg["seg_area"].astype(float)
        regime_groups.append((
            "Target Scale (YOLO FPN Strides)",
            [
                ("Tiny (<256 px²; <16²)", area < 256.0),
                ("Small (256–1024 px²; 16²–32²)", (area >= 256.0) & (area < 1024.0)),
                ("Medium (1024–4096 px²; 32²–64²)", (area >= 1024.0) & (area < 4096.0)),
                ("Large (>4096 px²; >64²)", area >= 4096.0),
            ],
        ))

    if "yolo_input_area" in df_reg.columns and "seg_area" in df_reg.columns:
        valid_scale = df_reg[["yolo_input_area", "seg_area"]].dropna()
        if len(valid_scale) > 20 and float(np.max(np.abs(valid_scale["yolo_input_area"] - valid_scale["seg_area"]))) > 1.0:
            y_area = df_reg["yolo_input_area"].astype(float)
            regime_groups.append((
                "YOLO 800×800 Input Scale (Letterboxed)",
                [
                    ("Input Tiny (<256 px²)", y_area < 256.0),
                    ("Input Small (256–1024 px²)", (y_area >= 256.0) & (y_area < 1024.0)),
                    ("Input Medium (1024–4096 px²)", (y_area >= 1024.0) & (y_area < 4096.0)),
                    ("Input Large (>4096 px²)", y_area >= 4096.0),
                ],
            ))

    if "bbox_fill_ratio" in df_reg.columns and df_reg["bbox_fill_ratio"].notna().sum() > 20:
        fill = df_reg["bbox_fill_ratio"].astype(float)
        regime_groups.append((
            "HBB Foreground Fill Ratio",
            [
                ("Clutter-Heavy Box (<0.35)", fill < 0.35),
                ("Moderate Fill (0.35–0.65)", (fill >= 0.35) & (fill <= 0.65)),
                ("Tight Hull Fill (>0.65)", fill > 0.65),
            ],
        ))

    if "local_crowding_index" in df_reg.columns:
        c_idx = df_reg["local_crowding_index"].astype(float)
        regime_groups.append((
            "Local Spatial Crowding (Kernel)",
            [
                ("Isolated (C = 0)", c_idx <= 1e-6),
                ("Sparse (0 < C <= 0.5)", (c_idx > 1e-6) & (c_idx <= 0.5)),
                ("Moderate (0.5 < C <= 2.0)", (c_idx > 0.5) & (c_idx <= 2.0)),
                ("Dense Crowd (C > 2.0)", c_idx > 2.0),
            ],
        ))

    if "nearest_neighbor_px" in df_reg.columns:
        nnd = df_reg["nearest_neighbor_px"].astype(float)
        regime_groups.append((
            "Pairwise Proximity (NMS Conflict)",
            [
                ("NMS-Conflict (<32 px)", (nnd > 0.0) & (nnd < 32.0)),
                ("Clustered (32–80 px)", (nnd >= 32.0) & (nnd <= 80.0)),
                ("Isolated (>80 px / Alone)", (nnd > 80.0) | (nnd <= 0.0)),
            ],
        ))

    if "seg_CNR" in df_reg.columns:
        cnr = df_reg["seg_CNR"].astype(float)
        regime_groups.append((
            "CFAR Contrast-to-Noise (CNR)",
            [
                ("Sub-CFAR Low (<3.0)", cnr < 3.0),
                ("Moderate (3.0–8.0)", (cnr >= 3.0) & (cnr <= 8.0)),
                ("High Contrast (>8.0)", cnr > 8.0),
            ],
        ))

    if "bg_p95_to_target_mean" in df_reg.columns and df_reg["bg_p95_to_target_mean"].notna().sum() > 20:
        p95r = df_reg["bg_p95_to_target_mean"].astype(float)
        regime_groups.append((
            "OS-CFAR Peak Clutter Confuser (P95/μ)",
            [
                ("Clean Background (<0.50)", p95r < 0.50),
                ("Moderate Clutter (0.50–0.90)", (p95r >= 0.50) & (p95r < 0.90)),
                ("Bright Confuser (>=0.90)", p95r >= 0.90),
            ],
        ))

    if "bg_cv" in df_reg.columns and df_reg["bg_cv"].notna().sum() > 20:
        bcv = df_reg["bg_cv"].astype(float)
        regime_groups.append((
            "Background Speckle Texture (CV_bg)",
            [
                ("Homogeneous Sea (<0.35)", bcv < 0.35),
                ("Moderate Texture (0.35–0.70)", (bcv >= 0.35) & (bcv <= 0.70)),
                ("Heterogeneous Clutter (>0.70)", bcv > 0.70),
            ],
        ))

    if "target_cv" in df_reg.columns and df_reg["target_cv"].notna().sum() > 20:
        tcv = df_reg["target_cv"].astype(float)
        regime_groups.append((
            "Target Scatterer Fragmentation (CV_tgt)",
            [
                ("Uniform Hull (<0.35)", tcv < 0.35),
                ("Multi-Scatterer (0.35–0.60)", (tcv >= 0.35) & (tcv <= 0.60)),
                ("Fragmented Superstructure (>0.60)", tcv > 0.60),
            ],
        ))

    if "sidelobe_cross_ratio" in df_reg.columns and df_reg["sidelobe_cross_ratio"].notna().sum() > 20:
        slr = df_reg["sidelobe_cross_ratio"].astype(float)
        regime_groups.append((
            "Cardinal Sidelobe Spillover (+/×)",
            [
                ("No Sidelobe (<1.10)", slr < 1.10),
                ("Moderate Cross (1.10–1.50)", (slr >= 1.10) & (slr <= 1.50)),
                ("Strong Sidelobe (>1.50)", slr > 1.50),
            ],
        ))

    if "rotated_bbox_aspect" in df_reg.columns:
        asp = df_reg["rotated_bbox_aspect"].astype(float)
        regime_groups.append((
            "Hull Aspect Ratio (L/W)",
            [
                ("Compact (<2.0)", asp < 2.0),
                ("Standard Hull (2.0–4.0)", (asp >= 2.0) & (asp <= 4.0)),
                ("Elongated (>4.0)", asp > 4.0),
            ],
        ))

    if "obliqueness_sin2phi" in df_reg.columns and df_reg["obliqueness_sin2phi"].notna().sum() > 20:
        obl = df_reg["obliqueness_sin2phi"].astype(float)
        regime_groups.append((
            "Orientation Obliqueness |sin 2φ|",
            [
                ("Axis-Aligned (<0.35)", obl < 0.35),
                ("Intermediate (0.35–0.85)", (obl >= 0.35) & (obl <= 0.85)),
                ("Diagonal (>0.85)", obl > 0.85),
            ],
        ))

    if "location_type" in df_reg.columns:
        loc = df_reg["location_type"].astype(str).str.lower()
        regime_groups.append((
            "Scene Context",
            [
                ("Offshore", loc == "offshore"),
                ("Inshore", loc == "inshore"),
            ],
        ))

    return regime_groups


def run_regime_stratified_dif(
    df_test: pd.DataFrame,
    family_dif_df: pd.DataFrame,
    out_dir: Path,
    analyze: str,
    equated_dif_shifts: pd.DataFrame | None = None,
) -> tuple[list[str], pd.DataFrame]:
    """
    Layer 3: Principled Physics & YOLO FPN-Stride Regime-Stratified DIF Analysis.
      - Computes Family-level equated DIF means + paired Friedman significance per bin,
        exports `cirt_regime_stratified_family_dif_{analyze}.csv`, builds Markdown Table 7,
        and saves `figures/fig_regime_stratified_family_dif_{analyze}`.
      - When `equated_dif_shifts` (all 31 individual models) is supplied, ALSO computes
        per-model regime-stratified DIF means and two-sided Wilcoxon signed-rank p-values
        (testing H0: model DIF == 0 within each bin) and exports:
          * `cirt_regime_stratified_model_dif_{analyze}.csv`
          * `cirt_regime_stratified_model_dif_pvals_{analyze}.csv`
    """
    md_lines: list[str] = []
    avail_families = [f for f in DEFAULT_FAMILY_ORDER if f in family_dif_df.columns]
    if len(avail_families) < 2:
        return md_lines, pd.DataFrame()

    df_reg = pd.merge(df_test, family_dif_df[avail_families], left_on="id", right_index=True, how="inner")
    n_total = len(df_reg)
    if n_total == 0:
        return md_lines, pd.DataFrame()

    regime_groups = build_physics_regime_groups(df_reg)

    rows = []
    for dim_name, bins_list in regime_groups:
        for bin_label, mask in bins_list:
            sub = df_reg[mask.fillna(False)]
            n_bin = len(sub)
            if n_bin < 5:
                continue

            fam_means = {fam: float(sub[fam].mean()) for fam in avail_families}
            best_fam = min(fam_means, key=fam_means.get)   # Most negative DIF = strongest
            worst_fam = max(fam_means, key=fam_means.get)  # Most positive DIF = most vulnerable

            try:
                _, p_friedman = friedmanchisquare(*[sub[fam].to_numpy(dtype=float) for fam in avail_families])
            except Exception:
                p_friedman = np.nan

            p_str = (
                "<0.001**"
                if (pd.notna(p_friedman) and p_friedman < 0.001)
                else (
                    f"{p_friedman:.3f}*"
                    if (pd.notna(p_friedman) and p_friedman < 0.05)
                    else (f"{p_friedman:.3f}" if pd.notna(p_friedman) else "N/A")
                )
            )

            rec: dict[str, object] = {
                "Dimension": dim_name,
                "Regime_Bin": bin_label,
                "n": int(n_bin),
                "Pct": round(100.0 * n_bin / n_total, 1),
                "Consensus_b": round(float(sub["Consensus_Equated_b"].mean()), 3),
                "DIF_Std": round(float(sub["Equated_DIF_b_Std"].mean()), 3),
            }
            for fam in avail_families:
                rec[fam] = round(fam_means[fam], 3)
            rec["Best_Family"] = best_fam
            rec["Worst_Family"] = worst_fam
            rec["Friedman_p"] = p_str
            rows.append(rec)

    df_regime = pd.DataFrame(rows)
    if len(df_regime) == 0:
        return md_lines, df_regime

    df_regime.to_csv(out_dir / f"cirt_regime_stratified_family_dif_{analyze.lower()}.csv", index=False)

    # Individual 31-Model Regime-Stratified DIF + Per-Cell Wilcoxon Significance (for Fig. 7 Alt)
    if equated_dif_shifts is not None and len(equated_dif_shifts.columns) > 0:

        ordered_model_cols = sorted(list(equated_dif_shifts.columns), key=_model_sort_key)
        df_reg_m = pd.merge(
            df_test,
            equated_dif_shifts[ordered_model_cols],
            left_on="id",
            right_index=True,
            how="inner",
        )
        regime_groups_m = build_physics_regime_groups(df_reg_m)
        n_tot_m = max(len(df_reg_m), 1)

        model_val_rows = []
        model_pval_rows = []
        for dim_name, bins_list in regime_groups_m:
            for bin_label, mask in bins_list:
                sub_m = df_reg_m[mask.fillna(False)]
                n_bin = len(sub_m)
                if n_bin < 5:
                    continue

                try:
                    _, p_fried_m = friedmanchisquare(*[sub_m[m].to_numpy(dtype=float) for m in ordered_model_cols])
                except Exception:
                    p_fried_m = 1.0
                p_fried_str = (
                    "<0.001**"
                    if p_fried_m < 0.001
                    else (f"{p_fried_m:.3f}*" if p_fried_m < 0.05 else f"{p_fried_m:.3f}")
                )

                base_meta = {
                    "Dimension": dim_name,
                    "Regime_Bin": bin_label,
                    "n": int(n_bin),
                    "Pct": round(100.0 * n_bin / n_tot_m, 1),
                    "Consensus_b": round(float(sub_m["Consensus_Equated_b"].mean()), 3),
                    "DIF_Std": round(float(sub_m["Equated_DIF_b_Std"].mean()), 3),
                    "Friedman_p": p_fried_str,
                }
                v_rec = dict(base_meta)
                p_rec = dict(base_meta)

                for m_col in ordered_model_cols:
                    vals = sub_m[m_col].dropna().to_numpy(dtype=float)
                    if len(vals) >= 5:
                        v_rec[m_col] = round(float(np.mean(vals)), 4)
                        try:
                            _, p_w = wilcoxon(vals, alternative="two-sided")
                            p_rec[m_col] = float(p_w)
                        except ValueError:
                            p_rec[m_col] = 1.0
                    else:
                        v_rec[m_col] = np.nan
                        p_rec[m_col] = 1.0

                model_val_rows.append(v_rec)
                model_pval_rows.append(p_rec)

        pd.DataFrame(model_val_rows).to_csv(
            out_dir / f"cirt_regime_stratified_model_dif_{analyze.lower()}.csv", index=False
        )
        pd.DataFrame(model_pval_rows).to_csv(
            out_dir / f"cirt_regime_stratified_model_dif_pvals_{analyze.lower()}.csv", index=False
        )

    # Append Section 7 Markdown Table
    md_lines.append("## 7. Physics & YOLO FPN-Stride Regime-Stratified Family DIF Analysis")
    md_lines.append(
        "*Interpretation: Negative values indicate a relative advantage (easier than the 31-model consensus); "
        "positive values indicate a relative vulnerability. `Friedman_p` tests whether family differences within each regime are statistically significant (`*` $p<0.05$, `**` $p<0.001$).*"
    )
    md_lines.append(df_regime.to_markdown(index=False))
    md_lines.append("")

    # Generate publication-grade Regime-Stratified Family DIF Heatmap
    fig_dir = out_dir / "figures"
    mat = df_regime[avail_families].to_numpy(dtype=float)
    vmax = float(max(0.10, np.percentile(np.abs(mat), 96)))

    fig_h = max(6.0, 0.34 * len(df_regime) + 1.6)
    fig, ax = plt.subplots(figsize=(9.2, fig_h))
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")

    ax.set_xticks(np.arange(len(avail_families)))
    ax.set_xticklabels(avail_families, fontweight="bold")
    y_labels = [f"{r['Regime_Bin']}  (n={r['n']})" for _, r in df_regime.iterrows()]
    ax.set_yticks(np.arange(len(df_regime)))
    ax.set_yticklabels(y_labels, fontsize=8.6)

    # Annotate cells and draw thin horizontal separators between physical dimensions
    prev_dim = None
    for r_idx, row in df_regime.iterrows():
        if prev_dim is not None and row["Dimension"] != prev_dim:
            ax.axhline(r_idx - 0.5, color="black", linewidth=1.3)
        prev_dim = row["Dimension"]

        for c_idx in range(len(avail_families)):
            val = mat[r_idx, c_idx]
            txt_col = "white" if abs(val) > 0.58 * vmax else "black"
            ax.text(c_idx, r_idx, f"{val:+.3f}", ha="center", va="center", color=txt_col, fontsize=8.2, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax, fraction=0.032, pad=0.02)
    cbar.set_label(r"Mean Equated DIF ($\Delta \tilde{b}_{\mathrm{family}}$; Blue = Strength, Red = Vulnerability)")
    ax.set_title(
        f"Regime-Stratified Equated Family DIF Across Physical & FPN-Stride Bins ({analyze} Test Split)",
        fontweight="bold",
        pad=12,
    )
    fig.tight_layout()
    _save_fig_dual(fig, fig_dir, f"fig_regime_stratified_family_dif_{analyze.lower()}")

    return md_lines, df_regime


def analyze_cirt_outputs(
    cirt_dir: Path | str | None = None,
    chars_file: Path | str | None = None,
    analyze: str = "SSDD",
    run_explanatory_rf: bool = True,
    run_regime_binning: bool = True,
):
    """
    Unified 3-Layer CIRT 4PL Diagnostic, Non-Monotonic Explanatory IRT, and Regime-Stratified
    Architectural DIF Pipeline:
      - Exact Test-Split Mean-Sigma Scale Equating for both difficulty (b_tilde) and discrimination (a_tilde = a * sigma_b)
      - Layer 1: Global monotonic Spearman correlations (including crowding, OS-CFAR clutter, & wrap-around-safe obliqueness)
      - Layer 2: Pruned Consensus Random Forest (CV R^2, Permutation Importance, PDP+ICE, 6-Family DIF PDPs)
      - Layer 3: Principled Physics & YOLO FPN-Stride Regime-Stratified Family & 31-Model DIF tables & heatmaps
    """
    if cirt_dir is None:
        cirt_dir = OUTPUT_DIR / f"CIRT_logit_sdt_{analyze}"
    else:
        cirt_dir = Path(cirt_dir)

    if chars_file is None:
        chars_file = DATA_DIR / f"{analyze}_chars.feather"
    else:
        chars_file = Path(chars_file)

    df_chars = load_with_id(chars_file, analyze=analyze).reset_index()
    df_chars = _ensure_derived_physical_features(df_chars)

    eval_files = sorted(glob(str(cirt_dir / "cirt_model_evaluations_*.csv")))
    param_files = sorted(glob(str(cirt_dir / "cirt_target_parameters_*.csv")))

    report_lines: list[str] = [
        f"# CIRT 4PL Diagnostic, Explanatory IRT & Equated Architectural DIF Report ({analyze})",
        "",
    ]

    # =========================================================================
    # 1. ANALYZE MODEL EVALUATIONS (ABILITY THETA vs. mAP50 & PERSON-FIT)
    # =========================================================================
    eval_summaries = []
    loaded_evals: dict[str, pd.DataFrame] = {}

    for fpath in eval_files:
        fname = Path(fpath).name
        model_tag = fname.replace("cirt_model_evaluations_", "").replace(".csv", "")
        if model_tag.endswith("_irt"):
            continue
        try:
            df_ev = pd.read_csv(fpath)
        except Exception as e:
            print(f"Skipping {fname} (read error: {e})")
            continue

        if len(df_ev) == 0 or "CIRT_Logit_Ability_Theta" not in df_ev.columns:
            continue

        canon_name, _, _ = resolve_arch_info(model_tag)
        df_ev["epoch"] = df_ev["Model_Name"].apply(extract_epoch_num)
        loaded_evals[canon_name] = df_ev

        valid_map = df_ev.dropna(subset=["CIRT_Logit_Ability_Theta", "mAP50"])
        if len(valid_map) > 5:
            rho_all, _ = spearmanr(valid_map["CIRT_Logit_Ability_Theta"], valid_map["mAP50"])
            r_all, _ = pearsonr(valid_map["CIRT_Logit_Ability_Theta"], valid_map["mAP50"])
            # Pre-mosaic-off / pre-saturation correlation (Epochs 0..250)
            pre_sat = valid_map[valid_map["epoch"] <= 250]
            rho_pre250, _ = (
                spearmanr(pre_sat["CIRT_Logit_Ability_Theta"], pre_sat["mAP50"])
                if len(pre_sat) > 5
                else (np.nan, np.nan)
            )
        else:
            rho_all, r_all, rho_pre250 = np.nan, np.nan, np.nan

        # Top checkpoint by Theta vs Top checkpoint by mAP50
        top_theta_row = df_ev.sort_values("CIRT_Logit_Ability_Theta", ascending=False).iloc[0]
        top_map_row = df_ev.sort_values("mAP50", ascending=False).iloc[0]
        top_hybrid_row = df_ev.sort_values("Final_Global_Hybrid_Score", ascending=False).iloc[0]

        # Early vs Late Person-Fit Outfit MSE (Diagnosing Factor 4 Guessing)
        early_mask = (df_ev["epoch"] >= 0) & (df_ev["epoch"] < 50)
        late_mask = df_ev["epoch"] >= 450
        early_outfit = float(df_ev.loc[early_mask, "Person_Fit_Outfit_MSE"].mean()) if early_mask.any() else np.nan
        late_outfit = float(df_ev.loc[late_mask, "Person_Fit_Outfit_MSE"].mean()) if late_mask.any() else np.nan

        eval_summaries.append({
            "Architecture": canon_name,
            "Spearman_All": round(float(rho_all), 4),
            "Spearman_Ep0_250": round(float(rho_pre250), 4),
            "Pearson_All": round(float(r_all), 4),
            "Peak_Theta_Ep": int(top_theta_row["epoch"]),
            "Peak_Theta": round(float(top_theta_row["CIRT_Logit_Ability_Theta"]), 3),
            "mAP50_at_Peak_Theta": round(float(top_theta_row["mAP50"]), 4),
            "Peak_mAP50_Ep": int(top_map_row["epoch"]),
            "Peak_mAP50": round(float(top_map_row["mAP50"]), 4),
            "Peak_Hybrid_Ep": int(top_hybrid_row["epoch"]),
            "Early_Outfit_MSE": round(early_outfit, 4),
            "Late_Outfit_MSE": round(late_outfit, 4),
        })

    if eval_summaries:
        df_eval_sum = pd.DataFrame(eval_summaries).sort_values("Architecture", key=lambda s: s.map(_model_sort_key)).reset_index(drop=True) # Careful this doesn't use wrong order
        report_lines.append("## 1. Model Ability ($\\theta$) vs. $\\text{mAP}_{50}$ (Full 500 Epochs vs. Pre-Saturation Epochs 0–250)")
        report_lines.append(df_eval_sum.to_markdown(index=False))
        report_lines.append("")


        # Plot Training Trajectories for available models
        fig, axes = plt.subplots(3, 1, figsize=(12, 11), sharex=True)
        for canon_name in sorted(loaded_evals.keys(), key=_model_sort_key):
            df_ep = loaded_evals[canon_name].sort_values("epoch") # changes here
            axes[0].plot(df_ep["epoch"], df_ep["CIRT_Logit_Ability_Theta"], label=canon_name, alpha=0.85)
            axes[1].plot(df_ep["epoch"], df_ep["mAP50"], label=canon_name, alpha=0.85)
            axes[2].plot(df_ep["epoch"], df_ep["Person_Fit_Outfit_MSE"], label=canon_name, alpha=0.85)

        axes[0].set_ylabel(r"Latent Ability ($\theta$)")
        axes[0].set_title("Training Progression: CIRT Logit Ability, Test mAP50, and Person-Fit Outfit MSE")
        axes[0].legend(loc="lower right", ncol=4, fontsize=9)
        axes[0].grid(True, linestyle=":", alpha=0.6)

        axes[1].set_ylabel(r"Test $\mathrm{mAP}_{50}$")
        axes[1].grid(True, linestyle=":", alpha=0.6)

        axes[2].set_ylabel("Outfit MSE (Person Misfit)")
        axes[2].set_xlabel("Training Epoch")
        axes[2].set_yscale("log")
        axes[2].grid(True, linestyle=":", alpha=0.6)

        fig.tight_layout()
        fig.savefig(cirt_dir / "cirt_training_trajectories_diagnostic.png", dpi=300)
        plt.close(fig)

    # =========================================================================
    # 2. ANALYZE 4PL TARGET PARAMETERS (a, b, c, d) ACROSS ARCHITECTURES
    # =========================================================================
    param_summaries = []
    loaded_params: dict[str, pd.DataFrame] = {}

    for fpath in param_files:
        fname = Path(fpath).name
        model_tag = fname.replace("cirt_target_parameters_", "").replace(".csv", "")
        if model_tag.endswith("_irt"):
            continue
        try:
            df_p = pd.read_csv(fpath)
        except Exception as e:
            print(f"Skipping {fname} (read error: {e})")
            continue

        if len(df_p) == 0 or "CIRT_Logit_Difficulty_b" not in df_p.columns:
            continue

        canon_name, _, _ = resolve_arch_info(model_tag)
        loaded_params[canon_name] = df_p

        # Filter to test split to examine unseen evaluation distribution
        df_p_test = df_p[df_p["split"].str.lower() == "test"]
        if len(df_p_test) == 0:
            df_p_test = df_p

        b_std = float(df_p_test["CIRT_Logit_Difficulty_b"].std())
        inshore_b = df_p_test.loc[df_p_test["location_type"] == "inshore", "CIRT_Logit_Difficulty_b"].median()
        offshore_b = df_p_test.loc[df_p_test["location_type"] == "offshore", "CIRT_Logit_Difficulty_b"].median()
        # Standardized (Cohen's d / z-unit) inshore vs offshore difficulty gap
        z_inshore_gap = (inshore_b - offshore_b) / (b_std + 1e-8)

        param_summaries.append({
            "Architecture": canon_name,
            "b_Logit_P10": round(float(df_p_test["CIRT_Logit_Difficulty_b"].quantile(0.10)), 3),
            "b_Logit_Median": round(float(df_p_test["CIRT_Logit_Difficulty_b"].median()), 3),
            "b_Logit_P90": round(float(df_p_test["CIRT_Logit_Difficulty_b"].quantile(0.90)), 3),
            "a_Discrim_Median": round(float(df_p_test["CIRT_Discrimination_a"].median()), 3),
            "c_Floor_Mean": round(float(df_p_test["CIRT_Guessing_Floor_c"].mean()), 3),
            "d_Ceiling_Median": round(float(df_p_test["CIRT_Ceiling_d"].median()), 3),
            "Inshore_Minus_Offshore_b": round(float(inshore_b - offshore_b), 3),
            "Equated_Inshore_Gap_z": round(float(z_inshore_gap), 3),
            "Mean_Curve_MSE": round(float(df_p_test["Curve_Fit_MSE"].mean()), 5),
        })

    if param_summaries: # again sorting order changed here
        df_param_sum = pd.DataFrame(param_summaries).sort_values("Architecture", key=lambda s: s.map(_model_sort_key)).reset_index(drop=True)
        report_lines.append("## 2. 4PL Item Parameter Distributions on Unseen Test Split")
        report_lines.append(df_param_sum.to_markdown(index=False))
        report_lines.append("")


    # =========================================================================
    # 3. LAYER 1: EXACT TEST-SPLIT MEAN-SIGMA EQUATED SPEARMAN CORRELATIONS
    # =========================================================================
    phys_cols = [
        "seg_area",
        "yolo_input_area",
        "target_l",
        "target_w",
        "bbox_fill_ratio",
        "rotated_bbox_aspect",
        "obliqueness_sin2phi",
        "hv_alignment_cos2phi",
        "bbox_seg_SCR",
        "seg_SCR",
        "seg_CNR",
        "bbox_bg_variance",
        "bg_cv",
        "bg_p95_to_target_mean",
        "seg_variance",
        "target_cv",
        "sidelobe_cross_ratio",
        "local_crowding_index",
        "neighbors_within_2L",
        "neighbors_within_64px",
        "max_neighbor_iou",
        "nearest_neighbor_px",
        "image_target_count",
        "dist_to_edge_px",
    ]
    available_phys_cols = [c for c in phys_cols if c in df_chars.columns]

    if loaded_params and available_phys_cols:
        b_raw_all = pd.DataFrame({m: df.set_index("id")["CIRT_Logit_Difficulty_b"] for m, df in loaded_params.items()})
        a_raw_all = pd.DataFrame({m: df.set_index("id")["CIRT_Discrimination_a"] for m, df in loaded_params.items()})
        c_raw_all = pd.DataFrame({m: df.set_index("id")["CIRT_Guessing_Floor_c"] for m, df in loaded_params.items()})
        d_raw_all = pd.DataFrame({m: df.set_index("id")["CIRT_Ceiling_d"] for m, df in loaded_params.items()})

        # Restrict strictly to the unseen test split BEFORE Mean-Sigma equating so Tables 3–7 match 100%
        df_chars_test = df_chars[df_chars["split"].str.lower() == "test"].copy()
        if len(df_chars_test) == 0:
            df_chars_test = df_chars.copy()
        test_ids = [tid for tid in df_chars_test["id"] if tid in b_raw_all.index]

        b_test_raw = b_raw_all.loc[test_ids]
        a_test_raw = a_raw_all.loc[test_ids]
        c_test_raw = c_raw_all.loc[test_ids]
        d_test_raw = d_raw_all.loc[test_ids]

        # Exact Mean-Sigma Scale Equating on the Test Split:
        #   b_tilde_{i,m} = (b_{i,m} - mu_{b,m}) / sigma_{b,m}
        #   a_tilde_{i,m} = a_{i,m} * sigma_{b,m}
        #   c_{i,m} and d_{i,m} remain unstandardized absolute [0, 1] probabilities
        b_mean_m = b_test_raw.mean(axis=0)
        b_std_m = b_test_raw.std(axis=0) + 1e-8
        b_test_eq = (b_test_raw - b_mean_m) / b_std_m
        a_test_eq = a_test_raw.mul(b_std_m, axis=1)

        df_consensus_test = pd.DataFrame({
            "id": b_test_eq.index,
            "Consensus_Raw_b": b_test_raw.mean(axis=1).values,
            "Consensus_Equated_b": b_test_eq.mean(axis=1).values,
            "Equated_DIF_b_Std": b_test_eq.std(axis=1).values if b_test_eq.shape[1] > 1 else np.zeros(len(b_test_eq)),
            "Consensus_Equated_a": a_test_eq.mean(axis=1).values,
            "Consensus_c_Guessing_Floor": c_test_raw.mean(axis=1).values,
            "Consensus_d_Ceiling": d_test_raw.mean(axis=1).values,
        })

        df_full_test = pd.merge(df_consensus_test, df_chars_test, on="id", how="inner")
        df_full_test.to_csv(cirt_dir / f"cirt_consensus_test_items_{analyze.lower()}.csv", index=False)

        corr_rows = []
        target_irt_cols = [
            "Consensus_Equated_b",
            "Consensus_Equated_a",
            "Consensus_c_Guessing_Floor",
            "Consensus_d_Ceiling",
            "Equated_DIF_b_Std",
        ]

        for p_col in available_phys_cols:
            row_dict: dict[str, str | float] = {"SAR_Physical_Feature": p_col}
            for irt_col in target_irt_cols:
                sub = df_full_test[[p_col, irt_col]].dropna()
                if p_col == "nearest_neighbor_px":
                    # Filter out -1 sentinel for isolated single-ship images when computing distance correlation
                    sub = sub[sub[p_col] > 0]
                if len(sub) > 10 and sub[irt_col].std() > 1e-8 and sub[p_col].std() > 1e-8:
                    rho, pval = spearmanr(sub[p_col], sub[irt_col])
                    star = "**" if pval < 0.001 else ("*" if pval < 0.05 else "")
                    row_dict[irt_col] = f"{rho:+.3f}{star}"
                else:
                    row_dict[irt_col] = "N/A"
            corr_rows.append(row_dict)

        df_corr = pd.DataFrame(corr_rows)
        df_corr.to_csv(cirt_dir / f"cirt_physical_feature_correlations_{analyze.lower()}.csv", index=False)

        report_lines.append("## 3. Spearman Correlations: SAR Physical Characteristics vs. Test-Equated 4PL Parameters")
        report_lines.append(
            "*Note: `*` indicates $p < 0.05$, `**` indicates $p < 0.001$. Both $\\tilde{b}_{i,m}$ and "
            "$\\tilde{a}_{i,m} = a_{i,m}\\sigma_{b,m}$ are Mean-Sigma equated on the unseen test split.*"
        )
        report_lines.append(df_corr.to_markdown(index=False))
        report_lines.append("")


        # =====================================================================
        # 4 & 5. MEAN-SIGMA EQUATED CROSS-ARCHITECTURE DIF PROFILES
        # =====================================================================
        if len(loaded_params) >= 2:
            equated_dif_shifts = b_test_eq.sub(b_test_eq.mean(axis=1), axis=0)
            ordered_models = sorted(loaded_params.keys(), key=_model_sort_key)

            # Build family-level mean DIF matrix (index = item id, columns = YOLO families)
            fam_to_models: dict[str, list[str]] = {}
            for canon_name in ordered_models:
                _, fam, _ = resolve_arch_info(canon_name)
                fam_to_models.setdefault(fam, []).append(canon_name)
            family_dif_df = pd.DataFrame({
                fam: equated_dif_shifts[m_list].mean(axis=1)
                for fam, m_list in fam_to_models.items()
            })

            dif_corr_feats = [
                c for c in [
                    "seg_area",
                    "yolo_input_area",
                    "bbox_fill_ratio",
                    "seg_CNR",
                    "bg_p95_to_target_mean",
                    "bg_cv",
                    "bbox_bg_variance",
                    "target_cv",
                    "sidelobe_cross_ratio",
                    "local_crowding_index",
                    "nearest_neighbor_px",
                    "rotated_bbox_aspect",
                    "obliqueness_sin2phi",
                ]
                if c in df_full_test.columns and df_full_test[c].notna().sum() > 20
            ]

            dif_vuln_rows = []
            for canon_name in ordered_models:
                df_m = df_full_test.merge(
                    equated_dif_shifts[[canon_name]].rename(columns={canon_name: "Eq_DIF_Shift"}),
                    left_on="id",
                    right_index=True,
                    how="inner",
                )
                _, fam, scale = resolve_arch_info(canon_name)
                inshore_dif = df_m.loc[df_m["location_type"] == "inshore", "Eq_DIF_Shift"].mean()
                offshore_dif = df_m.loc[df_m["location_type"] == "offshore", "Eq_DIF_Shift"].mean()

                # Small-ship subset (bottom 25% of seg_area)
                q25_area = df_m["seg_area"].quantile(0.25)
                small_target_dif = df_m.loc[df_m["seg_area"] <= q25_area, "Eq_DIF_Shift"].mean()

                vuln_record: dict[str, str | float] = {
                    "Architecture": canon_name,
                    "Family": fam,
                    "Scale": scale,
                    "Inshore_Eq_DIF": round(float(inshore_dif), 3),
                    "Offshore_Eq_DIF": round(float(offshore_dif), 3),
                    "Small_Ship_Eq_DIF": round(float(small_target_dif), 3),
                }

                for p_col in dif_corr_feats:
                    sub = df_m[[p_col, "Eq_DIF_Shift"]].dropna()
                    if p_col == "nearest_neighbor_px":
                        sub = sub[sub[p_col] > 0]
                    if len(sub) > 10 and sub[p_col].std() > 1e-8:
                        rho, _ = spearmanr(sub[p_col], sub["Eq_DIF_Shift"])
                        vuln_record[f"r(DIF, {p_col})"] = round(float(rho), 3)
                dif_vuln_rows.append(vuln_record)

            df_dif_vuln = pd.DataFrame(dif_vuln_rows)
            df_dif_vuln.to_csv(cirt_dir / f"cirt_equated_architecture_dif_vulnerability_{analyze.lower()}.csv", index=False)

            report_lines.append("## 4. Mean-Sigma Equated Cross-Architecture DIF Profile ($\\Delta \\tilde{b}_{i, m} = \\tilde{b}_{i, m} - \\bar{\\tilde{b}}_i$)")
            report_lines.append(
                "*Interpretation: Each model's $b$ distribution is standardized to mean $0$, SD $1$ on the test split before subtracting the 31-model consensus difficulty $\\bar{\\tilde{b}}_i$. Positive values indicate relative struggle; negative values indicate relative strength.*"
            )
            report_lines.append(df_dif_vuln.drop(columns=["Family", "Scale"]).to_markdown(index=False))
            report_lines.append("")

            # =================================================================
            # 5. AGGREGATE BY YOLO FAMILY & MODEL SCALE
            # =================================================================
            num_cols = [c for c in df_dif_vuln.columns if c not in ["Architecture", "Family", "Scale"]]
            df_family_summary = df_dif_vuln.groupby("Family", as_index=False)[num_cols].mean().round(3).sort_values("Family", key=lambda s: s.map(lambda f: _FAM_RANK.get(f, 99))).reset_index(drop=True)
            report_lines.append("## 5. Equated DIF Vulnerability Aggregated by YOLO Generation Family")
            report_lines.append(df_family_summary.to_markdown(index=False))
            report_lines.append("")

            # =================================================================
            # 6. LAYER 2: NON-MONOTONIC PRUNED EXPLANATORY IRT (RF + PDP/ICE)
            # =================================================================
            if run_explanatory_rf:
                print(f"[{analyze}] Running Layer 2: Non-Monotonic Pruned Explanatory IRT (CV RF + PDP/ICE)...")
                eirt_md, _ = run_nonmonotonic_consensus_eirt(
                    df_test=df_full_test,
                    family_dif_df=family_dif_df,
                    out_dir=cirt_dir,
                    analyze=analyze,
                )
                report_lines.extend(eirt_md)

            # =================================================================
            # 7. LAYER 3: REGIME-STRATIFIED FAMILY & 31-MODEL DIF (PHYSICS & FPN BINS)
            # =================================================================
            if run_regime_binning:
                print(f"[{analyze}] Running Layer 3: Physics & FPN-Stride Regime-Stratified Family & 31-Model DIF...")
                regime_md, _ = run_regime_stratified_dif(
                    df_test=df_full_test,
                    family_dif_df=family_dif_df,
                    out_dir=cirt_dir,
                    analyze=analyze,
                    equated_dif_shifts=equated_dif_shifts,
                )
                report_lines.extend(regime_md)

    report_text = "\n".join(report_lines)
    report_path_tagged = cirt_dir / f"cirt_diagnostic_summary_report_{analyze.lower()}.md"
    with open(report_path_tagged, "w", encoding="utf-8") as f:
        f.write(report_text)

    print(report_text)
    print(f"\nSaved unified diagnostic & explanatory IRT report to: {report_path_tagged}")


if __name__ == "__main__":
    for dataset in DATASETS.keys():
        cirt_dir = OUTPUT_DIR / f"CIRT_logit_sdt_{dataset}"
        chars_file = DATA_DIR / f"{dataset}_chars.feather"
        analyze_cirt_outputs(cirt_dir, chars_file, analyze=dataset)

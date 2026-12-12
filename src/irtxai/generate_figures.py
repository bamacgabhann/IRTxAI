from glob import glob

import cv2
import gc
import os
import re
import warnings
from pathlib import Path
from typing import Any

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from scipy.stats import friedmanchisquare, wilcoxon
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import partial_dependence

from irtxai.compare_irt_training_experiment import _load_metrics_csv_safe, lookup_metric_series
from irtxai.continuous_irt import continuous_logistic_4pl
from irtxai.globals import DEFAULT_PLOT_PARAMS, DEFAULT_FAMILY_ORDER, DEFAULT_NANO_ARCHS, DEFAULT_FAMILY_COLORS, ARCHITECTURES, DATASETS
from irtxai.utils import generate_deterministic_id, load_with_id

load_dotenv()
warnings.filterwarnings("ignore")

OUTPUT_DIR: Path = Path.cwd() / os.getenv("OUTPUT_DIR", "OUTPUT")
DATA_DIR: Path = Path.cwd() / os.getenv("DATA_DIR", "data")
DATASETS_DIR: Path = Path.cwd() / os.getenv("DATASETS_DIR", "datasets")

PLOT_PARAMS = {
    **DEFAULT_PLOT_PARAMS,
    "font.family": "serif",
    "font.size": 9.2,
    "axes.labelsize": 9.8,
    "axes.titlesize": 10.0,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 7.6,
    "figure.titlesize": 11.4,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}
plt.rcParams.update(PLOT_PARAMS)

# Build case-insensitive lookup maps from globals.ARCHITECTURES
ARCH_META_LOWER: dict[str, tuple[str, dict]] = {
    name.lower(): (name, meta) for name, meta in ARCHITECTURES.items()
}

# Canonical family order (grouped chronologically via family_sort: 8, 9, 11, 12 [NMS] then 10, 26 [NMS-Free])
FAMILY_CANON_LOOKUP: dict[str, str] = {f.upper(): f for f in DEFAULT_FAMILY_ORDER}
NMS_FREE_FAMILIES = {"YOLOv10", "YOLO26"}

# 6 Core Physical Regime Dimensions actively discussed in Sections IV-D, V-D, and V-E
COMPACT_6_REGIME_DIMS: list[str] = [
    "Target Scale (YOLO FPN Strides)",
    "Local Spatial Crowding (Kernel)",
    "CFAR Contrast-to-Noise (CNR)",
    "OS-CFAR Peak Clutter Confuser (P95/μ)",
    "Cardinal Sidelobe Spillover (+/×)",
    "Hull Aspect Ratio (L/W)",
]

REGIME_PLOT_LABELS: dict[str, str] = {
    "Hardest 20% Ships": "Hardest 20% Ships",
    "Inshore Scene": "Inshore Scene",
    "Tiny (<256 px²)": r"Tiny ($<256\;\mathrm{px}^2$)",
    "Large (>4096 px²)": r"Large ($>4096\;\mathrm{px}^2$)",
    "Crowded (C > 0.5)": r"Crowded ($C>0.5$)",
    "Sub-CFAR Low CNR (<3.0)": r"Sub-CFAR Low CNR ($<3.0$)",
    "Bright Confuser (P95/μ >= 0.90)": r"Bright Confuser ($P_{95}/\mu \geq 0.90$)",
    "Elongated Hull (L/W > 4.0)": r"Elongated Hull ($L/W>4.0$)",
    "Strong Sidelobe (>1.50)": r"Strong Sidelobe ($>1.50$)",
}

EIRT_ORTHOGONAL_FEATS: list[str] = [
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
    "local_crowding_index",
    "max_neighbor_iou",
    "dist_to_edge_px",
    "is_inshore",
]


def _save_fig_dual(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    """Saves both 300 DPI PNG and Vector PDF."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.pdf", format="pdf", bbox_inches="tight")
    plt.close(fig)


def parse_val_and_stars(val: Any) -> tuple[float, str]:
    """Parses numeric or starred strings like `'-0.170**'` or `'+1.04'` into `(float, stars)`."""
    if pd.isna(val):
        return np.nan, ""
    s = str(val).strip()
    if s in ("", "N/A", "nan", "None"):
        return np.nan, ""
    stars = ""
    if s.endswith("**"):
        stars = "**"
        s = s[:-2]
    elif s.endswith("*"):
        stars = "*"
        s = s[:-1]
    s = s.replace("%", "").strip()
    try:
        return float(s), stars
    except ValueError:
        return np.nan, stars


def extract_epoch_num(checkpoint_name: str) -> int:
    """Extracts the integer epoch index from a checkpoint string."""
    if "epoch" in str(checkpoint_name):
        try:
            return int(str(checkpoint_name).split("epoch")[-1])
        except ValueError:
            return -1
    return -1


def get_arch_info(arch_tag: str) -> tuple[str, dict]:
    """
    Resolves any architecture tag (e.g. 'yolov8n', 'YOLOV10X', 'YOLO11m') to its canonical
    display name and metadata dictionary from `odetect_irt.globals.ARCHITECTURES`.
    """
    key = arch_tag.strip().lower()
    if key in ARCH_META_LOWER:
        return ARCH_META_LOWER[key]
    if key.startswith("yolo10") and ("yolov10" + key[6:]) in ARCH_META_LOWER:
        return ARCH_META_LOWER["yolov10" + key[6:]]

    # Graceful fallback if an unlisted architecture is ever encountered
    m = re.match(r"^(yolov?\d+)([a-z])$", key)
    fam_raw = m.group(1).upper() if m else key.upper()
    fam = FAMILY_CANON_LOOKUP.get(fam_raw, fam_raw)
    return arch_tag, {
        "family": fam,
        "size": "",
        "size_category": "",
        "letter": m.group(2) if m else "",
        "family_sort": 99,
        "size_sort": 99,
        "layers": 0,
        "parameters": 0,
        "GFLOPs": 0.0,
    }


def resolve_arch_canonical(raw_name: str) -> tuple[str, str]:
    key = str(raw_name).strip().lower()
    for cname, meta in ARCHITECTURES.items():
        if cname.lower() == key:
            return cname, str(meta["family"])
    return raw_name, "OTHER"


def build_image_lookup_index(analyze: str = "SSDD", datasets_dir: Path | None = None) -> dict[str, Path]:
    """Indexes all image filenames across splits for O(1) SAR inset cropping."""
    if datasets_dir is None:
        datasets_dir = DATASETS_DIR

    lookup: dict[str, Path] = {}
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    splits_cfg = DATASETS.get(analyze, {}).get("splits", {})

    for _, fractions in splits_cfg.items():
        for _, frac_cfg in fractions.items():
            img_rel = frac_cfg.get("images")
            if not img_rel:
                continue
            img_dir = datasets_dir / img_rel
            if not img_dir.is_dir():
                continue
            for p in img_dir.iterdir():
                if p.is_file() and p.suffix.lower() in valid_exts:
                    lookup[p.name] = p
    return lookup


def parse_r2_from_report(cirt_dir: Path, analyze: str) -> tuple[str, str]:
    for candidate in (
        cirt_dir / f"cirt_diagnostic_summary_report_{analyze.lower()}.md",
        cirt_dir / "cirt_diagnostic_summary_report.md",
    ):
        if candidate.is_file():
            txt = candidate.read_text(encoding="utf-8")
            m_cv = re.search(r"Cross-Validated \$R\^2 = ([0-9.]+)\$", txt)
            m_oob = re.search(r"Out-of-Bag \$R\^2 = ([0-9.]+)\$", txt)
            return (m_cv.group(1) if m_cv else ""), (m_oob.group(1) if m_oob else "")
    return "", ""


def _find_model_epoch_cols(columns: list[str], model_tag: str, analyze: str) -> dict[int, str]:
    """Returns {epoch_int: col_name} for `model_tag` inside a confidence DataFrame."""
    variants = [model_tag.lower()]

    ds_l = analyze.lower()
    ep_map: dict[int, str] = {}
    for col in columns:
        col_l = col.lower()
        for v in variants:
            m = re.match(rf"^{re.escape(v)}_{re.escape(ds_l)}_epoch(\d+)$", col_l)
            if m:
                ep_map[int(m.group(1))] = col
                break
    return ep_map


def _build_shared_regime_groups(df_reg: pd.DataFrame) -> list[tuple[str, list[tuple[str, pd.Series]]]]:
    """
    Defines the canonical physical SAR & YOLO FPN-stride regime bins used across SSDD and HRSID
    (matches `analyze_cirt_results.build_physics_regime_groups` 1-to-1 for fallback computation).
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


def _compute_model_regime_tables(
    df_full_test: pd.DataFrame,
    equated_dif_test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Fallback on-the-fly calculator for individual 31-model regime-stratified DIF means and
    two-sided Wilcoxon signed-rank p-values (testing H0: model DIF == 0 inside each bin).
    """
    fam_order_idx = {f: i for i, f in enumerate(DEFAULT_FAMILY_ORDER)}

    def _sort_key(m_name: str) -> tuple[int, int, str]:
        _, meta = get_arch_info(m_name)
        return (fam_order_idx.get(meta["family"], 99), int(meta["size_sort"]), m_name)

    ordered_models = sorted(list(equated_dif_test.columns), key=_sort_key)
    df_reg = pd.merge(df_full_test, equated_dif_test[ordered_models], left_on="id", right_index=True, how="inner")
    regime_groups = _build_shared_regime_groups(df_reg)
    n_total = max(len(df_reg), 1)

    val_rows, pval_rows = [], []
    for dim_name, bins_list in regime_groups:
        for bin_label, mask in bins_list:
            sub = df_reg[mask.fillna(False)]
            n_bin = len(sub)
            if n_bin < 5:
                continue

            try:
                _, p_fried = friedmanchisquare(*[sub[m].to_numpy(dtype=float) for m in ordered_models])
            except ValueError:
                p_fried = 1.0
            p_f_str = "<0.001**" if p_fried < 0.001 else (f"{p_fried:.3f}*" if p_fried < 0.05 else f"{p_fried:.3f}")

            base = {
                "Dimension": dim_name,
                "Regime_Bin": bin_label,
                "n": int(n_bin),
                "Pct": round(100.0 * n_bin / n_total, 1),
                "Friedman_p": p_f_str,
            }
            vr, pr = dict(base), dict(base)
            for m in ordered_models:
                vals = sub[m].dropna().to_numpy(dtype=float)
                if len(vals) >= 5:
                    vr[m] = float(np.mean(vals))
                    try:
                        _, pw = wilcoxon(vals, alternative="two-sided")
                        pr[m] = float(pw)
                    except ValueError:
                        pr[m] = 1.0
                else:
                    vr[m] = np.nan
                    pr[m] = 1.0
            val_rows.append(vr)
            pval_rows.append(pr)

    return pd.DataFrame(val_rows), pd.DataFrame(pval_rows)


def load_dataset_bundle(cirt_dir: Path | str, chars_file: Path | str, analyze: str) -> dict:
    """
    Loads all CIRT evaluations, 4PL target parameters, physical characteristics, and
    pre-computed EIRT/regime tables for a single dataset (`SSDD` or `HRSID`), performing
    exact test-split Mean-Sigma equating for both b and a.
    """
    cirt_path = Path(cirt_dir)
    chars_path = Path(chars_file)

    df_chars = load_with_id(chars_path, analyze=analyze).reset_index()

    eval_files = sorted(glob(str(cirt_path / "cirt_model_evaluations_*.csv")))
    param_files = sorted(glob(str(cirt_path / "cirt_target_parameters_*.csv")))

    loaded_evals: dict[str, pd.DataFrame] = {}
    for fpath in eval_files:
        m_tag = Path(fpath).name.replace("cirt_model_evaluations_", "").replace(".csv", "")
        if m_tag.endswith("_irt"):
            continue
        df_ev = pd.read_csv(fpath)
        if "Model_Name" in df_ev.columns and "CIRT_Logit_Ability_Theta" in df_ev.columns:
            df_ev["epoch"] = df_ev["Model_Name"].apply(extract_epoch_num)
            canon_name, _ = get_arch_info(m_tag)
            loaded_evals[canon_name] = df_ev

    loaded_params: dict[str, pd.DataFrame] = {}
    for fpath in param_files:
        m_tag = Path(fpath).name.replace("cirt_target_parameters_", "").replace(".csv", "")
        if m_tag.endswith("_irt"):
            continue
        df_p = pd.read_csv(fpath)
        if "CIRT_Logit_Difficulty_b" in df_p.columns:
            canon_name, _ = get_arch_info(m_tag)
            loaded_params[canon_name] = df_p

    if not loaded_evals or not loaded_params:
        raise RuntimeError(f"[{analyze}] Missing CIRT evaluation or parameter CSVs in {cirt_path}")

    # Build raw matrices across all targets
    b_raw_all = pd.DataFrame({m: df.set_index("id")["CIRT_Logit_Difficulty_b"] for m, df in loaded_params.items()})
    a_raw_all = pd.DataFrame({m: df.set_index("id")["CIRT_Discrimination_a"] for m, df in loaded_params.items()})
    c_raw_all = pd.DataFrame({m: df.set_index("id")["CIRT_Guessing_Floor_c"] for m, df in loaded_params.items()})
    d_raw_all = pd.DataFrame({m: df.set_index("id")["CIRT_Ceiling_d"] for m, df in loaded_params.items()})

    # Full-dataset consensus (for training coreset export)
    b_eq_all = (b_raw_all - b_raw_all.mean(axis=0)) / (b_raw_all.std(axis=0) + 1e-8)
    df_consensus_all = pd.DataFrame({
        "id": b_eq_all.index,
        "Consensus_Raw_b": b_raw_all.mean(axis=1).values,
        "Consensus_Equated_b": b_eq_all.mean(axis=1).values,
        "Equated_DIF_b_Std": b_eq_all.std(axis=1).values,
        "Consensus_a_Discrimination": a_raw_all.mean(axis=1).values,
        "Consensus_c_Guessing_Floor": c_raw_all.mean(axis=1).values,
        "Consensus_d_Ceiling": d_raw_all.mean(axis=1).values,
    })
    df_full = pd.merge(df_consensus_all, df_chars, on="id", how="inner")

    # Exact Test-Split Mean-Sigma Equating (matches analyze_cirt_results.py Tables 3–7 100%)
    df_chars_test = df_chars[df_chars["split"].str.lower() == "test"].copy()
    if len(df_chars_test) == 0:
        df_chars_test = df_chars.copy()
    test_ids = [tid for tid in df_chars_test["id"] if tid in b_raw_all.index]

    b_test_raw = b_raw_all.loc[test_ids]
    a_test_raw = a_raw_all.loc[test_ids]
    c_test_raw = c_raw_all.loc[test_ids]
    d_test_raw = d_raw_all.loc[test_ids]

    b_std_m = b_test_raw.std(axis=0) + 1e-8
    b_test_eq = (b_test_raw - b_test_raw.mean(axis=0)) / b_std_m
    a_test_eq = a_test_raw.mul(b_std_m, axis=1)

    # Family-level equated DIF matrix on unseen test split
    equated_dif_shifts = b_test_eq.sub(b_test_eq.mean(axis=1), axis=0)
    fam_to_models: dict[str, list[str]] = {}
    for m_name in loaded_params.keys():
        _, meta = get_arch_info(m_name)
        fam_to_models.setdefault(meta["family"], []).append(m_name)
    family_dif_test = pd.DataFrame({
        fam: equated_dif_shifts[m_list].mean(axis=1)
        for fam, m_list in fam_to_models.items()
    })

    df_consensus_test = pd.DataFrame({
        "id": b_test_eq.index,
        "Consensus_Raw_b": b_test_raw.mean(axis=1).values,
        "Consensus_Equated_b": b_test_eq.mean(axis=1).values,
        "Equated_DIF_b_Std": b_test_eq.std(axis=1).values,
        "Consensus_Equated_a": a_test_eq.mean(axis=1).values,
        "Consensus_a_Discrimination": a_test_raw.mean(axis=1).values,
        "Consensus_c_Guessing_Floor": c_test_raw.mean(axis=1).values,
        "Consensus_d_Ceiling": d_test_raw.mean(axis=1).values,
    })
    df_full_test = pd.merge(df_consensus_test, df_chars_test, on="id", how="inner")

    # Load optional pre-computed Layer 2 & Layer 3 tables from analyze_cirt_results.py
    regime_csv = cirt_path / f"cirt_regime_stratified_family_dif_{analyze.lower()}.csv"
    df_regime = pd.read_csv(regime_csv) if regime_csv.is_file() else None

    model_regime_csv = cirt_path / f"cirt_regime_stratified_model_dif_{analyze.lower()}.csv"
    model_regime_p_csv = cirt_path / f"cirt_regime_stratified_model_dif_pvals_{analyze.lower()}.csv"
    if model_regime_csv.is_file() and model_regime_p_csv.is_file():
        df_model_regime = pd.read_csv(model_regime_csv)
        df_model_regime_p = pd.read_csv(model_regime_p_csv)
    else:
        df_model_regime, df_model_regime_p = _compute_model_regime_tables(df_full_test, equated_dif_shifts)

    perm_csv = cirt_path / "EIRT" / f"eirt_permutation_importance_{analyze.lower()}.csv"
    df_perm = pd.read_csv(perm_csv) if perm_csv.is_file() else None

    vuln_csv_tagged = cirt_path / f"cirt_equated_architecture_dif_vulnerability_{analyze.lower()}.csv"
    vuln_csv_def = cirt_path / "cirt_equated_architecture_dif_vulnerability.csv"
    vuln_csv = vuln_csv_tagged if vuln_csv_tagged.is_file() else (vuln_csv_def if vuln_csv_def.is_file() else None)
    df_vuln = pd.read_csv(vuln_csv) if vuln_csv is not None else None

    img_lookup = build_image_lookup_index(analyze=analyze, datasets_dir=DATASETS_DIR)

    return {
        "name": analyze,
        "cirt_dir": cirt_path,
        "evals": loaded_evals,
        "params": loaded_params,
        "df_full": df_full,
        "df_full_test": df_full_test,
        "equated_dif_test": equated_dif_shifts,
        "family_dif_test": family_dif_test,
        "df_regime": df_regime,
        "df_model_regime": df_model_regime,
        "df_model_regime_p": df_model_regime_p,
        "df_perm": df_perm,
        "df_vuln": df_vuln,
        "img_lookup": img_lookup,
    }


def _align_regime_frames(
    df_s_in: pd.DataFrame,
    df_h_in: pd.DataFrame,
    curated_dims: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aligns SSDD and HRSID regime DataFrames on shared (Dimension, Regime_Bin) keys in canonical order."""
    df_s = df_s_in.copy()
    df_h = df_h_in.copy()
    if curated_dims is not None:
        df_s = df_s[df_s["Dimension"].isin(curated_dims)]
        df_h = df_h[df_h["Dimension"].isin(curated_dims)]

    merged_keys = pd.merge(
        df_s[["Dimension", "Regime_Bin"]],
        df_h[["Dimension", "Regime_Bin"]],
        on=["Dimension", "Regime_Bin"],
        how="inner",
    )
    if curated_dims is not None:
        dim_rank = {d: i for i, d in enumerate(curated_dims)}
        merged_keys["_dim_ord"] = merged_keys["Dimension"].map(lambda d: dim_rank.get(d, 999))
        merged_keys = merged_keys.sort_values("_dim_ord", kind="stable").drop(columns=["_dim_ord"]).reset_index(drop=True)

    df_s_aligned = pd.merge(merged_keys, df_s, on=["Dimension", "Regime_Bin"], how="left")
    df_h_aligned = pd.merge(merged_keys, df_h, on=["Dimension", "Regime_Bin"], how="left")
    return df_s_aligned, df_h_aligned


def _prepare_eirt_matrix(df_test: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Prepares clean, duplicate-free orthogonal physical feature matrix for PDP rendering."""
    df = df_test.copy()
    if "is_inshore" not in df.columns and "location_type" in df.columns:
        df["is_inshore"] = (df["location_type"].astype(str).str.lower() == "inshore").astype(float)

    avail = []
    for f in EIRT_ORTHOGONAL_FEATS:
        if f not in df.columns or df[f].notna().sum() <= 20 or df[f].std() <= 1e-8:
            continue
        # Skip yolo_input_area on HRSID where it is identical to seg_area
        if f == "yolo_input_area" and "seg_area" in avail:
            if float(np.nanmax(np.abs(df[f] - df["seg_area"]))) < 1.0:
                continue
        avail.append(f)

    df_clean = df.dropna(subset=avail + ["Consensus_Equated_b"]).reset_index(drop=True)
    return df_clean, avail


def _load_conf_test_subset(conf_path: Path, test_ids: list[str], analyze: str) -> pd.DataFrame:
    """Loads a confidence feather file and immediately slices strictly to `test_ids` to save RAM."""
    df_raw = pd.read_feather(conf_path)
    if "id" not in df_raw.columns:
        df_raw = generate_deterministic_id(df_raw, analyze).reset_index()
    df_test = df_raw[df_raw["id"].isin(set(test_ids))].copy()
    del df_raw
    gc.collect()
    return df_test.set_index("id").reindex(test_ids)


def audit_detections(analyze: str,) -> None:
    """
    Performs the full physics-agnostic Section IV-B test-item audit for `analyze` (SSDD or HRSID):
      - Raw vs. Epistemic-Discounted 31-model detection counts (Peak-mAP50 & longitudinal)
      - 4PL consensus parameter distributions & within-unanimous (31/31) spread
      - Spearman correlations between detection metrics and 4PL parameters
      - Selects 6 clean physics-agnostic item archetypes and caches their ICC + binned curves
    """
    print(f"\n[{analyze}] Running Section IV-B Physics-Agnostic Test Item Audit...")
    raw_conf_path = DATA_DIR / f"{analyze.lower()}_ground_truths.feather"
    disc_conf_path = DATA_DIR / f"{analyze.lower()}_ground_truths_discount_logit_sdt.feather"
    chars_file = DATA_DIR / f"{analyze.upper()}_chars.feather"
    cirt_dir = OUTPUT_DIR / f"CIRT_logit_sdt_{analyze.upper()}"

    df_chars = load_with_id(chars_file, analyze=analyze).reset_index()
    df_test_meta = df_chars[df_chars["split"].str.lower() == "test"].copy().reset_index(drop=True)
    test_ids = df_test_meta["id"].astype(str).tolist()
    n_test = len(test_ids)

    # 1. Load 31-model 4PL target parameters & epoch evaluations (Peak mAP50 epoch + theta trajectories)
    param_files = sorted(glob(str(cirt_dir / "cirt_target_parameters_*.csv")))
    eval_files = sorted(glob(str(cirt_dir / "cirt_model_evaluations_*.csv")))

    loaded_params: dict[str, pd.DataFrame] = {}
    for pf in param_files:
        m_tag = Path(pf).name.replace("cirt_target_parameters_", "").replace(".csv", "")
        if m_tag.endswith("_irt"):
            continue
        df_p = pd.read_csv(pf)
        if "id" in df_p.columns and "CIRT_Logit_Difficulty_b" in df_p.columns:
            loaded_params[m_tag] = df_p.set_index("id").reindex(test_ids)

    peak_map_ep_by_model: dict[str, int] = {}
    theta_by_model: dict[str, np.ndarray] = {}
    for ef in eval_files:
        m_tag = Path(ef).name.replace("cirt_model_evaluations_", "").replace(".csv", "")
        if m_tag.endswith("_irt"):
            continue
        df_ev = pd.read_csv(ef)
        if len(df_ev) == 0 or "Model_Name" not in df_ev.columns:
            continue
        df_ev["epoch"] = df_ev["Model_Name"].apply(lambda s: int(str(s).split("epoch")[-1]))
        df_ev_sorted = df_ev.sort_values("epoch")
        theta_by_model[m_tag] = df_ev_sorted["CIRT_Logit_Ability_Theta"].to_numpy(dtype=float)
        if "mAP50" in df_ev.columns and df_ev["mAP50"].notna().any():
            best_row = df_ev.sort_values("mAP50", ascending=False).iloc[0]
            peak_map_ep_by_model[m_tag] = int(best_row["epoch"])
        else:
            peak_map_ep_by_model[m_tag] = int(df_ev_sorted["epoch"].iloc[-1])

    model_tags = sorted(loaded_params.keys())
    n_models = len(model_tags)

    # Build test-split Mean-Sigma equated 4PL consensus tables
    b_raw_mat = pd.DataFrame({m: loaded_params[m]["CIRT_Logit_Difficulty_b"] for m in model_tags}, index=test_ids)
    a_raw_mat = pd.DataFrame({m: loaded_params[m]["CIRT_Discrimination_a"] for m in model_tags}, index=test_ids)
    c_raw_mat = pd.DataFrame({m: loaded_params[m]["CIRT_Guessing_Floor_c"] for m in model_tags}, index=test_ids)
    d_raw_mat = pd.DataFrame({m: loaded_params[m]["CIRT_Ceiling_d"] for m in model_tags}, index=test_ids)

    b_mean_m = b_raw_mat.mean(axis=0)
    b_std_m = b_raw_mat.std(axis=0) + 1e-8
    b_eq_mat = (b_raw_mat - b_mean_m) / b_std_m
    a_eq_mat = a_raw_mat.mul(b_std_m, axis=1)

    df_items = pd.DataFrame({
        "id": test_ids,
        "image_fname": df_test_meta["image_fname"].values,
        "Consensus_Raw_b": b_raw_mat.mean(axis=1).to_numpy(dtype=float),
        "Consensus_Equated_b": b_eq_mat.mean(axis=1).to_numpy(dtype=float),
        "Equated_DIF_b_Std": b_eq_mat.std(axis=1).to_numpy(dtype=float),
        "Consensus_Raw_a": a_raw_mat.mean(axis=1).to_numpy(dtype=float),
        "Consensus_Equated_a": a_eq_mat.mean(axis=1).to_numpy(dtype=float),
        "Consensus_c_Floor": c_raw_mat.mean(axis=1).to_numpy(dtype=float),
        "Consensus_d_Ceiling": d_raw_mat.mean(axis=1).to_numpy(dtype=float),
    })

    # 2. Extract Raw Detection Statistics (Peak-mAP50 per model + Full 15,500-ckpt & Early-100)
    print(f"[{analyze}] Scanning RAW confidences: {raw_conf_path.name} ...")
    df_raw_test = _load_conf_test_subset(raw_conf_path, test_ids=test_ids, analyze=analyze)

    raw_peak_025 = np.zeros(n_test, dtype=np.int32)
    raw_peak_050 = np.zeros(n_test, dtype=np.int32)
    raw_peak_conf_sum = np.zeros(n_test, dtype=np.float64)
    raw_traj_025_hits = np.zeros(n_test, dtype=np.int64)
    raw_traj_050_hits = np.zeros(n_test, dtype=np.int64)
    raw_early_025_hits = np.zeros(n_test, dtype=np.int64)
    raw_early_conf_sum = np.zeros(n_test, dtype=np.float64)
    total_ckpts = 0
    total_early_ckpts = 0
    raw_col_cols_by_model: dict[str, list[str]] = {}

    raw_cols_all = list(df_raw_test.columns)
    for m_tag in model_tags:
        ep_map = _find_model_epoch_cols(raw_cols_all, m_tag, analyze)
        if not ep_map:
            continue
        sorted_eps = sorted(ep_map.keys())
        ordered_cols = [ep_map[e] for e in sorted_eps]
        raw_col_cols_by_model[m_tag] = ordered_cols
        mat = df_raw_test[ordered_cols].fillna(0.0).to_numpy(dtype=np.float32)

        peak_ep = peak_map_ep_by_model.get(m_tag, sorted_eps[-1])
        peak_col_idx = sorted_eps.index(peak_ep) if peak_ep in sorted_eps else (len(sorted_eps) - 1)
        peak_vec = mat[:, peak_col_idx]

        raw_peak_025 += (peak_vec >= 0.25).astype(np.int32)
        raw_peak_050 += (peak_vec >= 0.50).astype(np.int32)
        raw_peak_conf_sum += peak_vec

        raw_traj_025_hits += np.sum(mat >= 0.25, axis=1)
        raw_traj_050_hits += np.sum(mat >= 0.50, axis=1)
        total_ckpts += mat.shape[1]

        early_idxs = [idx_e for idx_e, ep_v in enumerate(sorted_eps) if ep_v < 100]
        if early_idxs:
            early_mat = mat[:, early_idxs]
            raw_early_025_hits += np.sum(early_mat >= 0.25, axis=1)
            raw_early_conf_sum += np.sum(early_mat, axis=1)
            total_early_ckpts += len(early_idxs)

    # 3. Extract Epistemic-Discounted Detection Statistics
    print(f"[{analyze}] Scanning DISCOUNTED confidences: {disc_conf_path.name} ...")
    df_disc_test = _load_conf_test_subset(disc_conf_path, test_ids=test_ids, analyze=analyze)

    disc_peak_025 = np.zeros(n_test, dtype=np.int32)
    disc_peak_050 = np.zeros(n_test, dtype=np.int32)
    disc_peak_conf_sum = np.zeros(n_test, dtype=np.float64)
    disc_traj_025_hits = np.zeros(n_test, dtype=np.int64)
    disc_traj_050_hits = np.zeros(n_test, dtype=np.int64)
    disc_early_025_hits = np.zeros(n_test, dtype=np.int64)
    disc_early_conf_sum = np.zeros(n_test, dtype=np.float64)
    disc_cols_by_model: dict[str, list[str]] = {}

    disc_cols_all = list(df_disc_test.columns)
    for m_tag in model_tags:
        ep_map = _find_model_epoch_cols(disc_cols_all, m_tag, analyze)
        if not ep_map:
            continue
        sorted_eps = sorted(ep_map.keys())
        ordered_cols = [ep_map[e] for e in sorted_eps]
        disc_cols_by_model[m_tag] = ordered_cols
        mat = df_disc_test[ordered_cols].fillna(0.0).to_numpy(dtype=np.float32)

        peak_ep = peak_map_ep_by_model.get(m_tag, sorted_eps[-1])
        peak_col_idx = sorted_eps.index(peak_ep) if peak_ep in sorted_eps else (len(sorted_eps) - 1)
        peak_vec = mat[:, peak_col_idx]

        disc_peak_025 += (peak_vec >= 0.25).astype(np.int32)
        disc_peak_050 += (peak_vec >= 0.50).astype(np.int32)
        disc_peak_conf_sum += peak_vec

        disc_traj_025_hits += np.sum(mat >= 0.25, axis=1)
        disc_traj_050_hits += np.sum(mat >= 0.50, axis=1)

        early_idxs = [idx_e for idx_e, ep_v in enumerate(sorted_eps) if ep_v < 100]
        if early_idxs:
            early_mat = mat[:, early_idxs]
            disc_early_025_hits += np.sum(early_mat >= 0.25, axis=1)
            disc_early_conf_sum += np.sum(early_mat, axis=1)

    denom_ckpts = max(total_ckpts, 1)
    denom_early = max(total_early_ckpts, 1)

    df_items["Raw_Peak_Det_025"] = raw_peak_025
    df_items["Disc_Peak_Det_025"] = disc_peak_025
    df_items["Drop_Peak_Det_025"] = raw_peak_025 - disc_peak_025
    df_items["Raw_Peak_Det_050"] = raw_peak_050
    df_items["Disc_Peak_Det_050"] = disc_peak_050
    df_items["Drop_Peak_Det_050"] = raw_peak_050 - disc_peak_050
    df_items["Raw_Peak_MeanConf"] = raw_peak_conf_sum / max(n_models, 1)
    df_items["Disc_Peak_MeanConf"] = disc_peak_conf_sum / max(n_models, 1)

    df_items["Raw_Traj_DetPct_025"] = 100.0 * raw_traj_025_hits / denom_ckpts
    df_items["Disc_Traj_DetPct_025"] = 100.0 * disc_traj_025_hits / denom_ckpts
    df_items["Drop_Traj_DetPct_025"] = df_items["Raw_Traj_DetPct_025"] - df_items["Disc_Traj_DetPct_025"]

    df_items["Raw_Traj_DetPct_050"] = 100.0 * raw_traj_050_hits / denom_ckpts
    df_items["Disc_Traj_DetPct_050"] = 100.0 * disc_traj_050_hits / denom_ckpts
    df_items["Drop_Traj_DetPct_050"] = df_items["Raw_Traj_DetPct_050"] - df_items["Disc_Traj_DetPct_050"]

    df_items["Early100_Raw_DetPct_025"] = 100.0 * raw_early_025_hits / denom_early
    df_items["Early100_Disc_DetPct_025"] = 100.0 * disc_early_025_hits / denom_early
    df_items["Early100_Drop_DetPct_025"] = df_items["Early100_Raw_DetPct_025"] - df_items["Early100_Disc_DetPct_025"]
    df_items["Early100_Drop_MeanConf"] = (raw_early_conf_sum - disc_early_conf_sum) / denom_early

    # Save per-item table
    df_items.to_csv(cirt_dir / f"test_item_detection_and_4pl_{analyze.lower()}.csv", index=False)


def parse_target_pixel_bbox(row: pd.Series) -> tuple[int, int, int, int]:
    """Extracts integer pixel bounding box coordinates (xmin, ymin, xmax, ymax)."""
    img_w = int(row.get("image_w", 800))
    img_h = int(row.get("image_h", 800))

    if "norm_bbox" in row and row["norm_bbox"] is not None:
        nb = row["norm_bbox"]
        if isinstance(nb, (list, tuple, np.ndarray)) and len(nb) == 4:
            x1 = int(round(float(nb[0]) * img_w))
            y1 = int(round(float(nb[1]) * img_h))
            x2 = int(round(float(nb[2]) * img_w))
            y2 = int(round(float(nb[3]) * img_h))
            return max(0, x1), max(0, y1), min(img_w, max(x1 + 1, x2)), min(img_h, max(y1 + 1, y2))

    if "label_bbox" in row and isinstance(row["label_bbox"], str):
        nums = [float(x) for x in re.findall(r"[-+]?\d*\.\d+|\d+", row["label_bbox"])]
        if len(nums) == 4:
            x1, y1, x2, y2 = int(round(nums[0])), int(round(nums[1])), int(round(nums[2])), int(round(nums[3]))
            return max(0, x1), max(0, y1), min(img_w, max(x1 + 1, x2)), min(img_h, max(y1 + 1, y2))

    return 0, 0, min(64, img_w), min(64, img_h)


def extract_target_crop_with_bbox(
    row: pd.Series,
    img_lookup: dict[str, Path],
    context_scale: float = 3.0,
    min_half_size: int = 42,
) -> tuple[np.ndarray | None, tuple[int, int, int, int]]:
    """Loads grayscale SAR image and extracts a centered square context patch with local bbox."""
    fname = str(row.get("image_fname", ""))
    img_path = img_lookup.get(fname)
    if img_path is None or not img_path.is_file():
        return None, (0, 0, 0, 0)

    img_gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img_gray is None:
        return None, (0, 0, 0, 0)

    img_h, img_w = img_gray.shape[:2]
    x1, y1, x2, y2 = parse_target_pixel_bbox(row)
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    cx, cy = int(round(0.5 * (x1 + x2))), int(round(0.5 * (y1 + y2)))

    half_win = max(min_half_size, int(round(0.5 * max(bw, bh) * context_scale)))
    cx1, cy1 = max(0, cx - half_win), max(0, cy - half_win)
    cx2, cy2 = min(img_w, cx + half_win), min(img_h, cy + half_win)

    crop_gray = img_gray[cy1:cy2, cx1:cx2]
    if crop_gray.size == 0:
        return None, (0, 0, 0, 0)

    crop_rgb = cv2.cvtColor(crop_gray, cv2.COLOR_GRAY2RGB)
    return crop_rgb, (x1 - cx1, y1 - cy1, bw, bh)


def _extract_sar_target_chip(
    img_path: Path | None,
    norm_bbox: Any,
    pad_scale: float = 1.7,
    min_half_px: int = 38,
) -> tuple[np.ndarray | None, tuple[float, float, float, float] | None]:
    """
    Crops a square grayscale SAR chip centered on `norm_bbox = [x1, y1, x2, y2]` and returns
    (chip_uint8_contrast_stretched, local_bbox_in_chip_coords).
    """
    if img_path is None or not img_path.is_file() or norm_bbox is None:
        return None, None
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None, None

    h, w = img.shape[:2]
    arr = np.asarray(norm_bbox, dtype=float).ravel()
    if len(arr) < 4 or np.any(np.isnan(arr)):
        return None, None

    x1, y1, x2, y2 = arr[0] * w, arr[1] * h, arr[2] * w, arr[3] * h
    bw, bh = max(2.0, x2 - x1), max(2.0, y2 - y1)
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)

    half = max(min_half_px, int(round(0.5 * max(bw, bh) * pad_scale)))
    # Clamp crop box cleanly within image bounds
    cx1 = int(max(0, round(cx - half)))
    cy1 = int(max(0, round(cy - half)))
    cx2 = int(min(w, round(cx + half)))
    cy2 = int(min(h, round(cy + half)))
    if cx2 <= cx1 + 2 or cy2 <= cy1 + 2:
        return None, None

    chip = img[cy1:cy2, cx1:cx2].astype(np.float32)
    # Mild percentile stretch for crisp print legibility without washing out clutter
    p_lo, p_hi = float(np.percentile(chip, 2)), float(np.percentile(chip, 99.2))
    if p_hi > p_lo + 1.0:
        chip = np.clip((chip - p_lo) / (p_hi - p_lo), 0.0, 1.0)
    else:
        chip = chip / 255.0

    local_box = (x1 - cx1, y1 - cy1, bw, bh)
    return chip, local_box


def add_sar_target_inset(
    ax: plt.Axes,
    row: pd.Series,
    img_lookup: dict[str, Path],
    metric_badge_text: str,
    place_bottom_left: bool = False,
):
    """Embeds a framed SAR ship crop with highlighted ground-truth bbox inside an ICC subplot."""
    crop_rgb, (bx, by, bw, bh) = extract_target_crop_with_bbox(row, img_lookup)
    bounds = [0.03, 0.06, 0.30, 0.40] if place_bottom_left else [0.03, 0.54, 0.30, 0.40]

    ax_ins = ax.inset_axes(bounds)
    if crop_rgb is not None:
        ax_ins.imshow(crop_rgb, interpolation="nearest")
        rect = mpatches.Rectangle(
            (bx, by), bw, bh,
            linewidth=1.5, edgecolor="#00ffcc", facecolor="none", linestyle="-"
        )
        ax_ins.add_patch(rect)
    else:
        ax_ins.set_facecolor("#181c20")
        ax_ins.text(
            0.5, 0.5, f"{row['id']}\n(SAR Patch)",
            color="white", fontsize=7.5, ha="center", va="center", transform=ax_ins.transAxes
        )

    ax_ins.set_xticks([])
    ax_ins.set_yticks([])
    for spine in ax_ins.spines.values():
        spine.set_edgecolor("#00ffcc")
        spine.set_linewidth(1.2)

    ax_ins.set_title(
        metric_badge_text, fontsize=7.4, fontweight="bold", pad=2.5,
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#cccccc", alpha=0.92),
    )


def compute_family_best_unweighted(cirt_dir: Path) -> dict[str, dict[str, Any]]:
    """
    Scans all 31 baseline `cirt_model_evaluations_*.csv` files in `cirt_dir` and returns
    the highest-Peak-mAP50 unweighted model of ANY size (`n/t/s/m/b/l/c/x/e`) per YOLO family.
    """
    best_by_fam: dict[str, dict[str, Any]] = {}
    for fpath in sorted(glob(str(cirt_dir / "cirt_model_evaluations_*.csv"))):
        tag = Path(fpath).name.replace("cirt_model_evaluations_", "").replace(".csv", "")
        if tag.endswith("_irt"):
            continue
        df_ev = pd.read_csv(fpath)
        if df_ev.empty or "mAP50" not in df_ev.columns or df_ev["mAP50"].isna().all():
            continue
        cname, fam = resolve_arch_canonical(tag)
        peak_map = float(df_ev["mAP50"].max())
        peak_th = float(df_ev["CIRT_Logit_Ability_Theta"].max()) if "CIRT_Logit_Ability_Theta" in df_ev.columns else np.nan
        if fam not in best_by_fam or peak_map > best_by_fam[fam]["peak_map50"]:
            best_by_fam[fam] = {
                "model": cname,
                "peak_map50": peak_map,
                "peak_theta": peak_th,
            }
    return best_by_fam


def load_closed_loop_bundle(cirt_dir: Path, analyze: str) -> dict[str, Any]:
    """Loads all 6 Closed-Loop CSVs, baseline family-best records, and trajectory CSVs."""
    ds = analyze.lower()
    cl_dir = cirt_dir / "Closed_Loop_IRT_Validation"
    if not cl_dir.is_dir():
        raise FileNotFoundError(f"Closed-loop directory not found: {cl_dir}")

    def _read_opt(name: str) -> pd.DataFrame:
        p = cl_dir / name
        return pd.read_csv(p) if p.is_file() else pd.DataFrame()

    t1 = _read_opt(f"closed_loop_table1_trajectories_{ds}.csv")
    t2 = _read_opt(f"closed_loop_table2_tail_regimes_{ds}.csv")
    t3 = _read_opt(f"closed_loop_table3_item_shifts_{ds}.csv")
    t4 = _read_opt(f"closed_loop_table4_dif_mitigation_{ds}.csv")
    t5 = _read_opt(f"closed_loop_table5_regime_dif_shifts_{ds}.csv")
    t6 = _read_opt(f"closed_loop_table6_cross_domain_{ds}.csv")

    # Sort architectures in canonical NMS -> NMS-free order
    arch_rank = {a: i for i, a in enumerate(DEFAULT_NANO_ARCHS)}
    if not t1.empty:
        t1["_ord"] = t1["Architecture"].map(lambda a: arch_rank.get(a, 99))
        t1 = t1.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)

    # Load 500-epoch trajectories for Fig. 8 (IRT eval CSV + baseline eval CSV for mAP50)
    trajs: dict[str, dict[str, np.ndarray]] = {}
    for arch in DEFAULT_NANO_ARCHS:
        tag = arch.lower()
        irt_ev_p = cl_dir / f"cirt_model_evaluations_{tag}_irt.csv"
        base_ev_p = cirt_dir / f"cirt_model_evaluations_{tag}.csv"
        if not irt_ev_p.is_file():
            continue
        df_i = pd.read_csv(irt_ev_p).sort_values("epoch")
        d_rec: dict[str, np.ndarray] = {
            "ep_irt": df_i["epoch"].to_numpy(dtype=int),
            "theta_irt": df_i["CIRT_Logit_Ability_Theta"].to_numpy(dtype=float),
            "theta_base": df_i["Baseline_Logit_Ability_Theta"].to_numpy(dtype=float),
            "map_irt": df_i["mAP50"].to_numpy(dtype=float),
        }
        if base_ev_p.is_file():
            df_b = pd.read_csv(base_ev_p)
            df_b["epoch"] = df_b["Model_Name"].apply(extract_epoch_num)
            df_b = df_b.sort_values("epoch")
            d_rec["ep_base"] = df_b["epoch"].to_numpy(dtype=int)
            d_rec["map_base"] = df_b["mAP50"].to_numpy(dtype=float)
        else:
            d_rec["ep_base"] = d_rec["ep_irt"]
            d_rec["map_base"] = np.full_like(d_rec["map_irt"], np.nan)
        trajs[arch] = d_rec

    return {
        "name": analyze,
        "cirt_dir": cirt_dir,
        "cl_dir": cl_dir,
        "t1": t1,
        "t2": t2,
        "t3": t3,
        "t4": t4,
        "t5": t5,
        "t6": t6,
        "trajs": trajs,
        "family_best": compute_family_best_unweighted(cirt_dir),
    }


# =============================================================================
# MAIN FIGURE 1: LONGITUDINAL LEARNING DYNAMICS (2x3)
# =============================================================================
def plot_learning_dynamics_dual(ssdd: dict, hrsid: dict, fig_dir: Path) -> None:
    """
    Longitudinal Learning Dynamics 2x3 Composite:
      Row 1 (SSDD):  (a) Test mAP50(t), (b) Anchored Ability theta(t), (c) Outfit MSE(t)
      Row 2 (HRSID): (d) Test mAP50(t), (e) Anchored Ability theta(t), (f) Outfit MSE(t)
    Plots smoothed family-median trajectories (solid = NMS, dashed = NMS-free) with subtle
    within-family min--max shading across all 31 YOLO architectures.
    """
    fig, axes = plt.subplots(2, 3, figsize=(15.4, 5.75), sharex=True)
    panel_letters = [["a", "b", "c"], ["d", "e", "f"]]

    for r_i, (ds_lbl, bundle, map_ylim) in enumerate([
        ("SSDD", ssdd, (0.65, 1.005)),
        ("HRSID", hrsid, (0.45, 0.955)),
    ]):
        ax_m, ax_t, ax_o = axes[r_i]
        evals = bundle["evals"]

        # Group epoch DataFrames by canonical YOLO family
        fam_dfs: dict[str, list[pd.DataFrame]] = {f: [] for f in DEFAULT_FAMILY_ORDER}
        for m_tag, df_ev in evals.items():
            _, meta = get_arch_info(m_tag)
            fam = meta["family"]
            if fam in fam_dfs:
                fam_dfs[fam].append(df_ev.sort_values("epoch"))

        for fam in DEFAULT_FAMILY_ORDER:
            dfs = fam_dfs[fam]
            if not dfs:
                continue
            col = DEFAULT_FAMILY_COLORS[fam]
            ls = "--" if fam in NMS_FREE_FAMILIES else "-"
            lw = 2.0 if fam in ("YOLO11", "YOLOv10", "YOLO26") else 1.65

            # Align all models in family onto common epoch axis
            common_eps = sorted(set.intersection(*(set(d["epoch"].astype(int)) for d in dfs)))
            ep_arr = np.array(common_eps, dtype=int)

            def _agg_family(col_name: str, win: int = 7) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                mat = np.vstack([
                    d.set_index("epoch").loc[common_eps, col_name].to_numpy(dtype=float)
                    for d in dfs
                ])
                med = pd.Series(np.nanmedian(mat, axis=0)).rolling(win, min_periods=1, center=True).mean().to_numpy()
                lo = pd.Series(np.nanmin(mat, axis=0)).rolling(win, min_periods=1, center=True).mean().to_numpy()
                hi = pd.Series(np.nanmax(mat, axis=0)).rolling(win, min_periods=1, center=True).mean().to_numpy()
                return med, lo, hi

            for ax_cur, metric_col in [
                (ax_m, "mAP50"),
                (ax_t, "CIRT_Logit_Ability_Theta"),
                (ax_o, "Person_Fit_Outfit_MSE"),
            ]:
                med, lo, hi = _agg_family(metric_col)
                ax_cur.fill_between(ep_arr, lo, hi, color=col, alpha=0.11, linewidth=0)
                ax_cur.plot(ep_arr, med, color=col, linestyle=ls, linewidth=lw, label=fam)

        for ax_cur in (ax_m, ax_t, ax_o):
            ax_cur.axvline(150, color="#555555", linestyle="-.", alpha=0.50, linewidth=0.9)
            ax_cur.grid(True, linestyle=":", alpha=0.50)
            ax_cur.set_xlim(0, 499)
            if r_i == 1:
                ax_cur.set_xlabel("Training Epoch")

        ax_m.set_ylim(*map_ylim)
        ax_m.set_ylabel(rf"{ds_lbl} $\mathrm{{mAP}}_{{50}}$")
        ax_m.set_title(rf"({panel_letters[r_i][0]}) {ds_lbl} Unseen Test $\mathrm{{mAP}}_{{50}}(t)$", fontweight="bold", pad=5)

        ax_t.set_ylabel(r"Latent Ability $\theta(t)$")
        ax_t.set_title(rf"({panel_letters[r_i][1]}) {ds_lbl} Anchored IRT Ability $\theta(t)$", fontweight="bold", pad=5)

        ax_o.set_yscale("log")
        ax_o.set_ylabel("Outfit MSE (Log)")
        ax_o.set_title(rf"({panel_letters[r_i][2]}) {ds_lbl} Person-Fit Outfit MSE$(t)$", fontweight="bold", pad=5)

    handles, labels = [], []
    for fam in DEFAULT_FAMILY_ORDER:
        ls = "--" if fam in NMS_FREE_FAMILIES else "-"
        tag = f"{fam} (NMS-free)" if fam in NMS_FREE_FAMILIES else fam
        handles.append(plt.Line2D([0], [0], color=DEFAULT_FAMILY_COLORS[fam], linestyle=ls, linewidth=2.1))
        labels.append(tag)

    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=6, frameon=True, fontsize=8.1)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.925], h_pad=0.85, w_pad=0.9)
    _save_fig_dual(fig, fig_dir, "fig1_learning_dynamics")


# =============================================================================
# MAIN FIGURE 2: 1x4 WRIGHT MAPS & TEST INFORMATION CURVES STRIP
# =============================================================================
def _compute_4pl_test_information(df_p_test: pd.DataFrame, theta_grid: np.ndarray) -> np.ndarray:
    """Evaluates exact 4PL Fisher Test Information I(theta) = sum_i I_i(theta) over `theta_grid`."""
    a = df_p_test["CIRT_Discrimination_a"].to_numpy(dtype=float)[:, None]
    b = df_p_test["CIRT_Logit_Difficulty_b"].to_numpy(dtype=float)[:, None]
    c = df_p_test["CIRT_Guessing_Floor_c"].to_numpy(dtype=float)[:, None]
    d = df_p_test["CIRT_Ceiling_d"].to_numpy(dtype=float)[:, None]
    th = theta_grid[None, :]

    z = np.clip(-a * (th - b), -60.0, 60.0)
    psi = 1.0 / (1.0 + np.exp(z))
    p_hat = np.clip(c + (d - c) * psi, 1e-5, 1.0 - 1e-5)
    num = (a ** 2) * ((d - c) ** 2) * (psi ** 2) * ((1.0 - psi) ** 2)
    denom = p_hat * (1.0 - p_hat)
    return np.nansum(num / denom, axis=0)


def plot_wright_map_and_information_dual(ssdd: dict, hrsid: dict, fig_dir: Path) -> None:
    """
    Revised Fig. 2 (1x4 Full-Page-Width Horizontal Strip):
      (a) SSDD Item-Person Wright Map        (b) SSDD Test Information Curve I(theta)
      (c) HRSID Item-Person Wright Map       (d) HRSID Test Information Curve I(theta)
    Panels (a) and (c) let the stacked offshore/inshore item histograms span ~85% of the
    vertical axis, overlay the empirical Checkpoint Ability distribution for Epochs >= 25
    across all 31 architectures (on a clean secondary density axis), and plot the 31
    converged Peak-theta markers cleanly in the upper-right open space.
    """
    fig, axes = plt.subplots(1, 4, figsize=(16.2, 3.65))
    specs = [
        ("SSDD", ssdd, (-3.2, 1.65), axes[0], axes[1], "a", "b"),
        ("HRSID", hrsid, (-5.1, 3.15), axes[2], axes[3], "c", "d"),
    ]

    rng = np.random.default_rng(42)

    for ds_lbl, bundle, xlim, ax_w, ax_i, l_w, l_i in specs:
        df_t = bundle["df_full_test"]
        evals = bundle["evals"]
        params = bundle["params"]

        # --- Wright Map Panel: Stacked Offshore vs. Inshore Raw Difficulty ---
        b_col = "Consensus_Raw_b"
        loc = df_t["location_type"].astype(str).str.lower() if "location_type" in df_t.columns else pd.Series("offshore", index=df_t.index)
        b_off = df_t.loc[loc != "inshore", b_col].dropna().to_numpy(dtype=float)
        b_in = df_t.loc[loc == "inshore", b_col].dropna().to_numpy(dtype=float)

        bins = np.linspace(xlim[0], xlim[1], 32)
        counts_off, _ = np.histogram(b_off, bins=bins)
        counts_in, _ = np.histogram(b_in, bins=bins)
        bin_centers = 0.5 * (bins[:-1] + bins[1:])
        bin_w = bins[1] - bins[0]

        ax_w.bar(
            bin_centers, counts_off, width=bin_w * 0.90, color="#6baed6", alpha=0.82,
            edgecolor="white", linewidth=0.3, label="Offshore Items", zorder=2,
        )
        ax_w.bar(
            bin_centers, counts_in, bottom=counts_off, width=bin_w * 0.90, color="#fb6a4a", alpha=0.82,
            edgecolor="white", linewidth=0.3, label="Inshore Items", zorder=2,
        )

        max_cnt = float(np.max(counts_off + counts_in)) if len(counts_off) > 0 else 10.0

        # --- Overlay Checkpoint Ability theta (Epochs >= 25 across all 31 models) ---
        ep25_list: list[np.ndarray] = []
        peak_thetas_all: list[float] = []
        for m_tag, df_ev in evals.items():
            th_ep25 = df_ev.loc[df_ev["epoch"] >= 25, "CIRT_Logit_Ability_Theta"].dropna().to_numpy(dtype=float)
            if len(th_ep25) > 0:
                ep25_list.append(th_ep25)
            peak_thetas_all.append(float(df_ev["CIRT_Logit_Ability_Theta"].max()))

        if ep25_list:
            ep25_all = np.concatenate(ep25_list)
            d_bins = np.linspace(float(np.min(ep25_all)), float(np.max(ep25_all)), 36)
            d_hist, _ = np.histogram(ep25_all, bins=d_bins, density=True)
            d_centers = 0.5 * (d_bins[:-1] + d_bins[1:])
            # Mild 3-bin smoothing strictly inside empirical [min, max] support (no leftward KDE bleed)
            d_smooth = pd.Series(d_hist).rolling(3, min_periods=1, center=True).mean().to_numpy()
            d_x = np.concatenate([[d_bins[0]], d_centers, [d_bins[-1]]])
            d_y = np.concatenate([[0.0], d_smooth, [0.0]])

            ax_w2 = ax_w.twinx()
            ax_w2.plot(d_x, d_y, color="#222222", linewidth=1.0, linestyle="-", zorder=4)
            ax_w2.set_ylim(0.0, 1.38 * float(np.max(d_smooth)) if np.max(d_smooth) > 0 else 1.0)
            ax_w2.set_yticks([])
            for sp_name in ("top", "right", "bottom", "left"):
                ax_w2.spines[sp_name].set_visible(False)

        # --- Plot 31 Converged Peak-theta markers in compact upper-right open space ---
        band_lo, band_hi = 0.90 * max_cnt, 1.05 * max_cnt
        for m_tag, df_ev in evals.items():
            _, meta = get_arch_info(m_tag)
            fam = meta["family"]
            pk_th = float(df_ev["CIRT_Logit_Ability_Theta"].max())
            mk = "^" if fam in NMS_FREE_FAMILIES else "o"
            y_jit = float(rng.uniform(band_lo, band_hi))
            ax_w.scatter(
                pk_th, y_jit, s=23, color=DEFAULT_FAMILY_COLORS.get(fam, "#333333"),
                marker=mk, edgecolor="black", linewidth=0.35, alpha=0.92, zorder=6,
            )

        if peak_thetas_all:
            pk_mid = float(np.clip(np.mean(peak_thetas_all), xlim[0] + 0.18 * (xlim[1] - xlim[0]), xlim[1] - 0.18 * (xlim[1] - xlim[0])))
            ax_w.text(
                pk_mid, 1.075 * max_cnt, r"Peak $\theta$ (31 models)",
                ha="center", va="bottom", fontsize=7.0, color="#222222", style="italic", zorder=7,
            )

        ax_w.set_xlim(*xlim)
        ax_w.set_ylim(0.0, 1.18 * max_cnt)
        ax_w.set_xlabel(r"Global Logit Scale ($b_i$ & $\theta$)")
        ax_w.set_ylabel("Test Ship Count")
        ax_w.set_title(f"({l_w}) {ds_lbl} Item-Person Wright Map", fontweight="bold", pad=5)
        ax_w.grid(True, axis="x", linestyle=":", alpha=0.45)
        if ds_lbl == "SSDD":
            w_handles = [
                mpatches.Patch(facecolor="#6baed6", alpha=0.82, label="Offshore Items"),
                mpatches.Patch(facecolor="#fb6a4a", alpha=0.82, label="Inshore Items"),
                plt.Line2D([0], [0], color="#222222", linewidth=1.2, label=r"Model $\theta$ (Ep $\geq$ 25)"),
            ]
            ax_w.legend(handles=w_handles, loc="upper left", frameon=True, fontsize=6.6, framealpha=0.90)

        # --- Test Information Curve Panel I(theta) ---
        th_grid = np.linspace(xlim[0], xlim[1], 240)
        fam_info: dict[str, list[np.ndarray]] = {f: [] for f in DEFAULT_FAMILY_ORDER}
        for m_tag, df_p in params.items():
            _, meta = get_arch_info(m_tag)
            fam = meta["family"]
            df_p_t = df_p[df_p["split"].str.lower() == "test"]
            if len(df_p_t) == 0:
                df_p_t = df_p
            if fam in fam_info:
                fam_info[fam].append(_compute_4pl_test_information(df_p_t, th_grid))

        # Highlight converged model Peak-theta zone
        if peak_thetas_all:
            th_min_c, th_max_c = float(np.min(peak_thetas_all)), float(np.max(peak_thetas_all))
            ax_i.axvspan(th_min_c, th_max_c, color="#d9d9d9", alpha=0.42, zorder=1, label=r"Converged $\theta$ Span")

        for fam in DEFAULT_FAMILY_ORDER:
            curves = fam_info[fam]
            if not curves:
                continue
            ls = "--" if fam in NMS_FREE_FAMILIES else "-"
            lw = 1.9 if fam in ("YOLO11", "YOLOv10", "YOLO26") else 1.5
            ax_i.plot(th_grid, np.median(curves, axis=0), color=DEFAULT_FAMILY_COLORS[fam], linestyle=ls, linewidth=lw, label=fam, zorder=3)

        ax_i.set_xlim(*xlim)
        ax_i.set_ylim(bottom=0.0)
        ax_i.set_xlabel(r"Global Logit Ability ($\theta$)")
        ax_i.set_ylabel(r"Test Information $I(\theta)$")
        ax_i.set_title(f"({l_i}) {ds_lbl} Test Information Curve", fontweight="bold", pad=5)
        ax_i.grid(True, linestyle=":", alpha=0.50)

    handles, labels = [], []
    for fam in DEFAULT_FAMILY_ORDER:
        ls = "--" if fam in NMS_FREE_FAMILIES else "-"
        handles.append(plt.Line2D([0], [0], color=DEFAULT_FAMILY_COLORS[fam], linestyle=ls, linewidth=2.0))
        labels.append(fam)
    handles.append(mpatches.Patch(facecolor="#d9d9d9", alpha=0.55, edgecolor="none"))
    labels.append(r"Converged Model Peak $\theta$ Span")

    # Placed strictly inside [0, 1] canvas so top edge never clips on PDF export
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.992), ncol=7, frameon=True, fontsize=7.9)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.875], w_pad=1.05)
    _save_fig_dual(fig, fig_dir, "fig2_wright_map_and_information")


# =============================================================================
# MAIN FIGURE 3: ITEM ARCHETYPES
# =============================================================================
def _extract_binned_raw_vs_disc_for_item(
    bundle: dict,
    ds_name: str,
    target_id: str,
    theta_lo: float,
    theta_hi: float,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """
    Extracts binned empirical Raw vs. Discounted mean confidence curves across theta for a
    single target ID (used strictly for Column 4 'Largest Epistemic Discount' in Fig. 3).
    """
    ds_l = ds_name.lower()
    raw_p = DATA_DIR / f"{ds_l}_ground_truths.feather"
    disc_p = DATA_DIR / f"{ds_l}_ground_truths_discount_logit_sdt.feather"
    evals = bundle["evals"]
    theta_by_model = {
        m: df_ev.sort_values("epoch")["CIRT_Logit_Ability_Theta"].to_numpy(dtype=float)
        for m, df_ev in evals.items()
    }

    def _read_single_row_binned(fpath: Path) -> tuple[np.ndarray, np.ndarray]:
        df_f = pd.read_feather(fpath)
        if "id" not in df_f.columns:
            df_f = generate_deterministic_id(df_f, ds_name).reset_index()
        sub = df_f[df_f["id"].astype(str) == str(target_id)]
        if sub.empty:
            del df_f
            gc.collect()
            return np.array([]), np.array([])
        row_s = sub.iloc[0]
        cols_all = list(df_f.columns)
        del df_f
        gc.collect()

        th_chunks, y_chunks = [], []
        for m_tag, th_vec in theta_by_model.items():
            variants = [m_tag.lower()]
            if m_tag.lower().startswith("yolov10"):
                variants.append(m_tag.lower().replace("yolov10", "yolo10"))
            ep_map: dict[int, str] = {}
            for c in cols_all:
                cl = c.lower()
                for v in variants:
                    m = re.match(rf"^{re.escape(v)}_{re.escape(ds_l)}_epoch(\d+)$", cl)
                    if m:
                        ep_map[int(m.group(1))] = c
                        break
            if len(ep_map) == len(th_vec):
                ordered_c = [ep_map[e] for e in sorted(ep_map.keys())]
                th_chunks.append(th_vec)
                y_chunks.append(np.nan_to_num(row_s[ordered_c].to_numpy(dtype=float), nan=0.0))

        if not th_chunks:
            return np.array([]), np.array([])
        th_all = np.concatenate(th_chunks)
        y_all = np.concatenate(y_chunks)
        edges = np.linspace(theta_lo, theta_hi, 17)
        bx, by = [], []
        for k in range(16):
            mk = (th_all >= edges[k]) & (th_all < edges[k + 1])
            if np.sum(mk) >= 10:
                bx.append(float(np.mean(th_all[mk])))
                by.append(float(np.mean(y_all[mk])))
        return np.array(bx), np.array(by)

    return _read_single_row_binned(raw_p), _read_single_row_binned(disc_p)


def plot_item_archetypes_dual(
    ssdd: dict,
    hrsid: dict,
    fig_dir: Path,
) -> None:
    """
    2x4 Physics-Agnostic Item Archetypes:
    """
    p_s = ssdd["cirt_dir"] / "test_item_detection_and_4pl_ssdd.csv"
    p_h = hrsid["cirt_dir"] / "test_item_detection_and_4pl_hrsid.csv"

    if not p_s.is_file():
        audit_detections('SSDD')
    if not p_h.is_file():
        audit_detections('HRSID')

    fig, axes = plt.subplots(2, 4, figsize=(16.4, 7.15))
    letters = ["a", "b", "c", "d", "e", "f", "g", "h"]

    for row_i, (ds_lbl, bundle, csv_p) in enumerate([("SSDD", ssdd, p_s), ("HRSID", hrsid, p_h)]):
        df_items = pd.read_csv(csv_p)
        params = bundle["params"]
        evals = bundle["evals"]
        n_models = len(params)

        all_thetas = np.concatenate([df_ev["CIRT_Logit_Ability_Theta"].to_numpy(dtype=float) for df_ev in evals.values()])
        theta_lo = float(np.percentile(all_thetas, 1))
        theta_hi = float(np.percentile(all_thetas, 99.5))
        x_grid = np.linspace(theta_lo, theta_hi, 250)

        # Map family -> model tags
        fam_to_mtags: dict[str, list[str]] = {}
        for m_tag in params.keys():
            _, meta = get_arch_info(m_tag)
            fam_to_mtags.setdefault(meta["family"], []).append(m_tag)

        # Replicate exact 4-archetype selection from `analyze_section_ivb_test_items.py`
        chosen_ids: set[str] = set()

        def _pick(df_cand: pd.DataFrame, col: str, asc: bool = False) -> pd.Series:
            sub = df_cand[~df_cand["id"].isin(chosen_ids)].sort_values(col, ascending=asc)
            r = sub.iloc[0] if len(sub) > 0 else df_items.sort_values(col, ascending=asc).iloc[0]
            chosen_ids.add(str(r["id"]))
            return r

        c1 = df_items[(df_items["Raw_Peak_Det_025"] == n_models) & (df_items["Consensus_d_Ceiling"] >= 0.85)]
        r1 = _pick(c1 if len(c1) > 0 else df_items, "Consensus_Equated_b", asc=True)

        c2 = df_items[df_items["Raw_Peak_Det_025"] <= int(np.percentile(df_items["Raw_Peak_Det_025"], 5))]
        r2 = _pick(c2 if len(c2) > 0 else df_items, "Consensus_Equated_b", asc=False)

        c3 = df_items[(df_items["Consensus_d_Ceiling"] >= 0.70) & (df_items["Consensus_c_Floor"] <= 0.20)]
        r3 = _pick(c3 if len(c3) > 0 else df_items, "Consensus_Equated_a", asc=False)

        c4 = df_items[df_items["Consensus_d_Ceiling"] >= 0.75]
        r4 = _pick(c4 if len(c4) > 0 else df_items, "Drop_Traj_DetPct_025", asc=False)

        archetypes_4 = [
            ("Lowest Difficulty\n(Easiest Consensus Item)", r1, False),
            ("Highest Difficulty\n(Hardest Consensus Item)", r2, False),
            ("Steepest Discrimination\n(Sharpest Ability Threshold)", r3, False),
            ("Largest Epistemic Discount\n(Max Raw → Disc. Suppression)", r4, True),
        ]

        bbox_by_id = dict(zip(bundle["df_full_test"]["id"].astype(str), bundle["df_full_test"]["norm_bbox"]))
        img_lookup = bundle["img_lookup"]

        for col_i, (title_lbl, row, show_raw) in enumerate(archetypes_4):
            ax = axes[row_i, col_i]
            tid = str(row["id"])
            img_fn = str(row["image_fname"])

            fam_curves: dict[str, np.ndarray] = {}
            for fam in DEFAULT_FAMILY_ORDER:
                m_list = fam_to_mtags.get(fam, [])
                ys = []
                for m_tag in m_list:
                    df_p = params[m_tag]
                    sub_p = df_p[df_p["id"].astype(str) == tid]
                    if len(sub_p) == 0:
                        continue
                    rp = sub_p.iloc[0]
                    ys.append(
                        continuous_logistic_4pl(
                            x_grid,
                            float(rp["CIRT_Discrimination_a"]),
                            float(rp["CIRT_Logit_Difficulty_b"]),
                            float(rp["CIRT_Guessing_Floor_c"]),
                            float(rp["CIRT_Ceiling_d"]),
                        )
                    )
                if ys:
                    fam_curves[fam] = np.mean(ys, axis=0)

            for fam in DEFAULT_FAMILY_ORDER:
                if fam not in fam_curves:
                    continue
                ls = "--" if fam in NMS_FREE_FAMILIES else "-"
                lw = 2.0 if fam in ("YOLO11", "YOLOv10", "YOLO26") else 1.55
                ax.plot(x_grid, fam_curves[fam], color=DEFAULT_FAMILY_COLORS[fam], linestyle=ls, linewidth=lw, zorder=3)

            if show_raw:
                (rbx, rby), (dbx, dby) = _extract_binned_raw_vs_disc_for_item(bundle, ds_lbl, tid, theta_lo, theta_hi)
                if len(rbx) > 0:
                    ax.plot(rbx, rby, color="#333333", linestyle=":", linewidth=1.8, marker="o", markersize=3.1, alpha=0.85, zorder=4)
                if len(dbx) > 0:
                    ax.plot(dbx, dby, color="#111111", linestyle="-.", linewidth=1.35, alpha=0.65, zorder=2)

            b_raw = float(row["Consensus_Raw_b"])
            if x_grid[0] <= b_raw <= x_grid[-1]:
                ax.axvline(b_raw, color="#444444", linestyle="--", linewidth=0.95, alpha=0.65, zorder=1)
            ax.axhline(0.25, color="#888888", linestyle=":", linewidth=0.75, alpha=0.55)
            ax.axhline(0.50, color="#888888", linestyle=":", linewidth=0.75, alpha=0.55)

            ax.set_xlim(float(x_grid[0]), float(x_grid[-1]))
            ax.set_ylim(-0.04, 1.06)
            ax.grid(True, linestyle=":", alpha=0.45)
            ax.set_title(f"({letters[row_i * 4 + col_i]}) {ds_lbl}: {title_lbl}", fontsize=9.1, fontweight="bold", pad=5)
            if col_i == 0:
                ax.set_ylabel(r"Detection Confidence ($P$)")
            if row_i == 1:
                ax.set_xlabel(r"Global Logit Ability ($\theta$)")

            mean_curve = np.mean(list(fam_curves.values()), axis=0)
            left_h = float(np.mean(mean_curve[: len(mean_curve) // 3]))
            right_h = float(np.mean(mean_curve[2 * len(mean_curve) // 3 :]))

            if left_h < 0.50:
                chip_loc, stat_pos, stat_ha, stat_va = "upper left", (0.97, 0.04), "right", "bottom"
            else:
                chip_loc, stat_pos, stat_ha, stat_va = "lower right", (0.03, 0.04), "left", "bottom"
            if right_h < 0.35:
                chip_loc, stat_pos, stat_ha, stat_va = "upper left", (0.97, 0.96), "right", "top"

            chip, local_box = _extract_sar_target_chip(img_lookup.get(img_fn), bbox_by_id.get(tid))
            if chip is not None:
                ax_in = inset_axes(ax, width="33%", height="37%", loc=chip_loc, borderpad=0.65)
                ax_in.imshow(chip, cmap="gray", vmin=0.0, vmax=1.0, aspect="equal")
                if local_box is not None:
                    lx, ly, lw_b, lh_b = local_box
                    ax_in.add_patch(mpatches.Rectangle((lx, ly), lw_b, lh_b, linewidth=1.35, edgecolor="#00ff44", facecolor="none"))
                ax_in.set_xticks([])
                ax_in.set_yticks([])
                for sp in ax_in.spines.values():
                    sp.set_edgecolor("#ffffff")
                    sp.set_linewidth(1.1)

            stat_text = (
                f"Raw@0.25: {int(row['Raw_Peak_Det_025'])}/31  |  Disc: {int(row['Disc_Peak_Det_025'])}/31\n"
                f"Traj: {row['Raw_Traj_DetPct_025']:.0f}% → {row['Disc_Traj_DetPct_025']:.0f}%\n"
                rf"$\bar{{\tilde{{b}}}}={row['Consensus_Equated_b']:+.2f},\;\bar{{\tilde{{a}}}}={row['Consensus_Equated_a']:.2f}$"
                "\n"
                rf"$c={row['Consensus_c_Floor']:.2f},\;d={row['Consensus_d_Ceiling']:.2f}$"
            )
            ax.text(
                stat_pos[0], stat_pos[1], stat_text, transform=ax.transAxes,
                ha=stat_ha, va=stat_va, fontsize=7.3,
                bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "edgecolor": "#bbbbbb", "alpha": 0.90},
                zorder=6,
            )

    handles, labels = [], []
    for fam in DEFAULT_FAMILY_ORDER:
        ls = "--" if fam in NMS_FREE_FAMILIES else "-"
        handles.append(plt.Line2D([0], [0], color=DEFAULT_FAMILY_COLORS[fam], linestyle=ls, linewidth=2.1))
        labels.append(fam)
    handles.append(plt.Line2D([0], [0], color="#333333", linestyle=":", marker="o", markersize=3.8, linewidth=1.8))
    labels.append("Raw Conf. (Pre-Discount, Col. 4)")

    # No suptitle — legend tucked snugly right above the `(a)--(d)` subplot titles
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.992), ncol=7, frameon=True, fontsize=8.4)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.938], h_pad=0.95, w_pad=0.85)
    _save_fig_dual(fig, fig_dir, "fig3_item_archetypes")


# =============================================================================
# MAIN FIGURE 4: 1x4 CONSENSUS EIRT STRIP (AREA, CROWDING, CNR, PERM. IMP.)
# =============================================================================
def plot_consensus_eirt_dual(ssdd: dict, hrsid: dict, fig_dir: Path) -> None:
    """
    1x4 Strip:
      (a) U-Shaped Area Curve (SSDD vs. HRSID)
      (b) Local Spatial Crowding Consensus PDP
      (c) CFAR Contrast-to-Noise Ratio (CNR) Consensus PDP
      (d) 5-Fold CV Permutation Importance (Top 9 orthogonal features, SSDD vs. HRSID)
    """
    fig, axes = plt.subplots(1, 4, figsize=(16.2, 3.65))
    ax_bath, ax_crowd, ax_cnr, ax_imp = axes

    cv_s, _ = parse_r2_from_report(ssdd["cirt_dir"], "SSDD")
    cv_h, _ = parse_r2_from_report(hrsid["cirt_dir"], "HRSID")
    r2_s_lbl = f"{float(cv_s):.2f}" if cv_s else "0.25"
    r2_h_lbl = f"{float(cv_h):.2f}" if cv_h else "0.78"

    # --- Panel (a): U-Shaped Scale Bathtub Curve ---
    scale_bins = [
        ("Tiny\n(<256)", lambda s: s < 256.0),
        ("Small\n(256–1k)", lambda s: (s >= 256.0) & (s < 1024.0)),
        ("Med.\n(1k–4k)", lambda s: (s >= 1024.0) & (s < 4096.0)),
        ("Large\n(>4,096)", lambda s: s >= 4096.0),
    ]
    x_pos = np.arange(len(scale_bins))
    for ds_lbl, bundle, col, mk, offset in [
        ("SSDD ($n=546$)", ssdd, "#ff7f0e", "s", -0.09),
        ("HRSID ($n=5,922$)", hrsid, "#1f77b4", "o", +0.09),
    ]:
        df_t = bundle["df_full_test"]
        means, sems, pcts = [], [], []
        for _, cond in scale_bins:
            sub = df_t.loc[cond(df_t["seg_area"].astype(float)), "Consensus_Equated_b"].dropna()
            means.append(float(sub.mean()))
            sems.append(float(sub.std() / np.sqrt(max(len(sub), 1))))
            pcts.append(100.0 * len(sub) / len(df_t))
        ax_bath.errorbar(
            x_pos + offset, means, yerr=1.96 * np.array(sems),
            color=col, marker=mk, markersize=5.8, linewidth=2.0, capsize=3.5, label=ds_lbl,
        )
        for xi, yi, pi in zip(x_pos + offset, means, pcts):
            dy = 0.09 if ds_lbl.startswith("HRSID") else -0.12
            ax_bath.text(xi, yi + dy, f"{pi:.1f}%", ha="center", va="center", fontsize=7.0, color=col, fontweight="bold")

    ax_bath.axhline(0.0, color="black", linestyle=":", linewidth=0.9, alpha=0.7)
    ax_bath.set_xticks(x_pos)
    ax_bath.set_xticklabels([b[0] for b in scale_bins], fontsize=7.8)
    ax_bath.set_ylabel(r"Consensus Difficulty ($\bar{\tilde{b}}_i$)")
    ax_bath.set_title('(a) Scale "Bathtub" Curve', fontweight="bold", pad=5)
    ax_bath.grid(True, linestyle=":", alpha=0.50)
    ax_bath.legend(loc="upper center", frameon=True, fontsize=7.2)

    # --- Panels (b) & (c): Consensus Random Forest PDPs (Crowding & CFAR CNR) ---
    df_s_eirt, feats_s = _prepare_eirt_matrix(ssdd["df_full_test"])
    df_h_eirt, feats_h = _prepare_eirt_matrix(hrsid["df_full_test"])

    rf_s = RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features="sqrt", random_state=42, n_jobs=-1)
    rf_s.fit(df_s_eirt[feats_s], df_s_eirt["Consensus_Equated_b"])

    rf_h = RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features="sqrt", random_state=42, n_jobs=-1)
    rf_h.fit(df_h_eirt[feats_h], df_h_eirt["Consensus_Equated_b"])

    for ax_p, feat, xlabel, title_p, ref_x in [
        (ax_crowd, "local_crowding_index", r"Local Crowding ($\sum e^{-d/64}$)", "(b) Local Crowding PDP", 2.0),
        (ax_cnr, "seg_CNR", "CFAR Contrast-to-Noise (CNR)", "(c) CFAR CNR PDP", 3.0),
    ]:
        ax_p.axhline(0.0, color="black", linestyle=":", linewidth=0.85, alpha=0.65)
        ax_p.axvline(ref_x, color="#666666", linestyle="--", linewidth=0.9, alpha=0.60)
        if feat in feats_h:
            pd_h = partial_dependence(rf_h, df_h_eirt[feats_h], [feat], percentiles=(0.02, 0.98), grid_resolution=60)
            gx_h = pd_h.get("grid_values", pd_h.get("values"))[0]
            ax_p.plot(gx_h, pd_h["average"][0], color="#1f77b4", linewidth=2.2, label="HRSID")
        if feat in feats_s:
            pd_s = partial_dependence(rf_s, df_s_eirt[feats_s], [feat], percentiles=(0.02, 0.98), grid_resolution=60)
            gx_s = pd_s.get("grid_values", pd_s.get("values"))[0]
            ax_p.plot(gx_s, pd_s["average"][0], color="#ff7f0e", linewidth=2.0, linestyle="--", label="SSDD")
        ax_p.set_xlabel(xlabel)
        ax_p.set_ylabel(r"Predicted $\bar{\tilde{b}}_i$")
        ax_p.set_title(title_p, fontweight="bold", pad=5)
        ax_p.grid(True, linestyle=":", alpha=0.50)
        ax_p.legend(loc="best", frameon=True, fontsize=7.3)

    # --- Panel (d): 5-Fold CV Permutation Importance (Top 9 Features) ---
    pretty_map = {
        "seg_area": "Seg. Area",
        "yolo_input_area": r"YOLO Inp. Area",
        "bbox_bg_variance": "Bg. Speckle Var.",
        "seg_CNR": "CFAR CNR",
        "bg_p95_to_target_mean": r"Peak Clutter",
        "rotated_bbox_aspect": "Aspect ($L/W$)",
        "obliqueness_sin2phi": r"Obliqueness",
        "local_crowding_index": "Crowding $C$",
        "bbox_fill_ratio": "HBB Fill Ratio",
        "bg_cv": r"Bg. Texture",
        "target_cv": r"Target Frag.",
        "sidelobe_cross_ratio": "Sidelobe (+/×)",
        "seg_variance": "Target Var.",
        "is_inshore": "Inshore",
        "dist_to_edge_px": "Edge Dist.",
    }
    pruned = {"bg_enl", "target_peak_to_mean", "hull_solidity", "rel_area_frac"}
    if ssdd["df_perm"] is not None and hrsid["df_perm"] is not None:
        h_p = hrsid["df_perm"][~hrsid["df_perm"]["Physical_Feature"].isin(pruned)]
        s_p = ssdd["df_perm"][~ssdd["df_perm"]["Physical_Feature"].isin(pruned)]
        df_pm = pd.merge(
            h_p[["Physical_Feature", "CV_Perm_Importance_Mean", "CV_Perm_Importance_SD"]].rename(
                columns={"CV_Perm_Importance_Mean": "H_Mean", "CV_Perm_Importance_SD": "H_SD"}
            ),
            s_p[["Physical_Feature", "CV_Perm_Importance_Mean", "CV_Perm_Importance_SD"]].rename(
                columns={"CV_Perm_Importance_Mean": "S_Mean", "CV_Perm_Importance_SD": "S_SD"}
            ),
            on="Physical_Feature",
            how="outer",
        ).fillna(0.0)
        df_pm["_rank"] = np.maximum(df_pm["H_Mean"], 2.2 * df_pm["S_Mean"])
        df_pm = df_pm.sort_values("_rank", ascending=False).head(9).sort_values("_rank", ascending=True)
        yp = np.arange(len(df_pm))
        bh = 0.37
        ax_imp.barh(
            yp + bh / 2, df_pm["H_Mean"], height=bh, xerr=df_pm["H_SD"],
            color="#1f77b4", edgecolor="black", linewidth=0.35, capsize=1.8,
            label=rf"HRSID ($R^2={r2_h_lbl}$)",
        )
        ax_imp.barh(
            yp - bh / 2, df_pm["S_Mean"], height=bh, xerr=df_pm["S_SD"],
            color="#ff7f0e", edgecolor="black", linewidth=0.35, capsize=1.8,
            label=rf"SSDD ($R^2={r2_s_lbl}$)",
        )
        ax_imp.set_yticks(yp)
        ax_imp.set_yticklabels([pretty_map.get(f, f) for f in df_pm["Physical_Feature"]], fontsize=7.7)
        ax_imp.axvline(0.0, color="black", linewidth=0.75)
        ax_imp.set_xlabel(r"5-Fold CV Perm.\ Imp.\ ($\Delta R^2$)")
        ax_imp.set_title("(d) EIRT Feature Importance", fontweight="bold", pad=5)
        ax_imp.grid(True, axis="x", linestyle=":", alpha=0.50)
        ax_imp.legend(loc="lower right", frameon=True, fontsize=7.0)

    fig.tight_layout(w_pad=1.0)
    _save_fig_dual(fig, fig_dir, "fig4_consensus_eirt")


# =============================================================================
# MAIN FIGURE 5: 1x4 FAMILY DIF STRIP (COMBINED BIFURCATION + 3 KEY PDPs)
# =============================================================================
def plot_arch_dif_dual(ssdd: dict, hrsid: dict, fig_dir: Path) -> None:
    """
    1x4 Strip:
      (a) Combined SSDD (hollow markers) & HRSID (filled markers) NMS vs. NMS-Free Bifurcation
      (b) HRSID Crowding Phase Transition (C ~ 3.2)
      (c) HRSID Tiny-vs.-Large Scale Inversion
      (d) SSDD Bright Confuser X-Split (P95_bg / mu_tgt)
    """
    fig, axes = plt.subplots(1, 4, figsize=(16.2, 3.65))
    ax_bif, ax_crowd, ax_scale, ax_conf = axes

    # --- Panel (a): Combined SSDD (Hollow) & HRSID (Filled) Log-Log Stability Bifurcation ---
    for ds_lbl, bundle, is_filled in [("SSDD", ssdd, False), ("HRSID", hrsid, True)]:
        for m_tag, df_ev in bundle["evals"].items():
            if m_tag not in bundle["params"]:
                continue
            _, meta = get_arch_info(m_tag)
            fam = meta["family"]
            sz = int(meta["size_sort"])
            df_p = bundle["params"][m_tag]
            df_p_t = df_p[df_p["split"].str.lower() == "test"]
            if len(df_p_t) == 0:
                df_p_t = df_p
            mse_val = float(df_p_t["Curve_Fit_MSE"].mean())
            late_outfit = float(df_ev.loc[df_ev["epoch"] >= 450, "Person_Fit_Outfit_MSE"].mean())

            mk = "^" if fam in NMS_FREE_FAMILIES else "o"
            fam_col = DEFAULT_FAMILY_COLORS.get(fam, "#333333")
            if is_filled:
                ax_bif.scatter(
                    mse_val, late_outfit, s=28 + 13 * sz,
                    facecolors=fam_col, edgecolors="black", linewidths=0.45,
                    marker=mk, alpha=0.88, zorder=4,
                )
            else:
                ax_bif.scatter(
                    mse_val, late_outfit, s=30 + 13 * sz,
                    facecolors="none", edgecolors=fam_col, linewidths=1.35,
                    marker=mk, alpha=0.92, zorder=3,
                )

    ax_bif.set_xscale("log")
    ax_bif.set_yscale("log")
    ax_bif.set_xlabel("Mean 4PL Curve-Fit MSE (Log)")
    ax_bif.set_ylabel("Late Outfit MSE (Ep 450–499)")
    ax_bif.set_title("(a) NMS vs. NMS-Free Bifurcation", fontweight="bold", pad=5)
    ax_bif.grid(True, which="both", linestyle=":", alpha=0.45)

    # Compact marker-key legend inside Panel (a)
    bif_handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#444444", markeredgecolor="black", markersize=5.5, label="HRSID (Filled)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="none", markeredgecolor="#444444", markeredgewidth=1.3, markersize=5.5, label="SSDD (Hollow)"),
        plt.Line2D([0], [0], marker="^", color="w", markerfacecolor="#d62728", markeredgecolor="black", markersize=5.8, label="NMS-Free (△)"),
    ]
    ax_bif.legend(handles=bif_handles, loc="lower right", frameon=True, fontsize=6.7, handletextpad=0.4)

    # --- Panels (b)–(d): 6-Family Non-Monotonic DIF PDPs ---
    def _fit_family_rfs(bundle: dict) -> tuple[pd.DataFrame, dict[str, RandomForestRegressor]]:
        df_c, feats = _prepare_eirt_matrix(bundle["df_full_test"])
        fam_df = bundle["family_dif_test"]
        fam_col_map = {c.upper(): c for c in fam_df.columns}
        df_m = pd.merge(df_c[["id"] + feats], fam_df, left_on="id", right_index=True, how="inner")
        X_m = df_m[feats].astype(float)
        rfs: dict[str, RandomForestRegressor] = {}
        for fam in DEFAULT_FAMILY_ORDER:
            c_match = fam_col_map.get(fam.upper())
            if c_match is None:
                continue
            rf = RandomForestRegressor(n_estimators=260, min_samples_leaf=8, max_features="sqrt", random_state=42, n_jobs=-1)
            rf.fit(X_m, df_m[c_match].to_numpy(dtype=float))
            rfs[fam] = rf
        return X_m, rfs

    X_h, rfs_h = _fit_family_rfs(hrsid)
    X_s, rfs_s = _fit_family_rfs(ssdd)

    pdp_specs = [
        (ax_crowd, X_h, rfs_h, "local_crowding_index", r"HRSID Crowding ($C = \sum e^{-d/64}$)",
         r"(b) HRSID Crowding Split ($C\approx 3.2$)", 3.2),
        (ax_scale, X_h, rfs_h, "seg_area", r"HRSID Seg.\ Area ($\mathrm{px}^2$)",
         "(c) HRSID Scale Inversion", 4096.0),
        (ax_conf, X_s, rfs_s, "bg_p95_to_target_mean", r"SSDD Peak Clutter ($P_{95,\mathrm{bg}}/\mu_{\mathrm{tgt}}$)",
         "(d) SSDD Bright Confuser Split", 0.90),
    ]

    for ax_p, X_df, rf_map, feat, xlabel, title_p, ref_x in pdp_specs:
        ax_p.axhline(0.0, color="black", linestyle=":", linewidth=0.95, alpha=0.75)
        ax_p.axvline(ref_x, color="#666666", linestyle="--", linewidth=0.90, alpha=0.60)
        if feat in X_df.columns:
            for fam in DEFAULT_FAMILY_ORDER:
                if fam not in rf_map:
                    continue
                pd_f = partial_dependence(rf_map[fam], X_df, [feat], percentiles=(0.02, 0.98), grid_resolution=55)
                gx = pd_f.get("grid_values", pd_f.get("values"))[0]
                gy = pd_f["average"][0]
                ls = "--" if fam in NMS_FREE_FAMILIES else "-"
                lw = 2.15 if fam in ("YOLO11", "YOLOv10", "YOLO26") else 1.55
                ax_p.plot(gx, gy, color=DEFAULT_FAMILY_COLORS[fam], linestyle=ls, linewidth=lw, label=fam)
        ax_p.set_xlabel(xlabel)
        ax_p.set_ylabel(r"Family DIF ($\Delta\tilde{b}$)")
        ax_p.set_title(title_p, fontweight="bold", pad=5)
        ax_p.grid(True, linestyle=":", alpha=0.50)

    # Shared top legend across all 6 families
    handles, labels = [], []
    for fam in DEFAULT_FAMILY_ORDER:
        ls = "--" if fam in NMS_FREE_FAMILIES else "-"
        tag = f"{fam} (NMS-free)" if fam in NMS_FREE_FAMILIES else fam
        handles.append(plt.Line2D([0], [0], color=DEFAULT_FAMILY_COLORS[fam], linestyle=ls, linewidth=2.1))
        labels.append(tag)

    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=6, frameon=True, fontsize=8.0)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.915], w_pad=1.0)
    _save_fig_dual(fig, fig_dir, "fig5_arch_dif")


# =============================================================================
# MAIN FIGURE 6: 31-MODEL SIZE-RESOLVED REGIME DIF HEATMAP (6 DIMS)
# =============================================================================
def plot_size_resolved_model_dif_compact(
    ssdd: dict,
    hrsid: dict,
    fig_dir: Path,
    curated_dims: list[str] | None = None,
) -> None:
    """
    6-Dimension 31-Model Size-Resolved Equated DIF Heatmap:
    Includes the 6 physical & architectural regime dimensions actively analyzed in Sections
    IV-D, V-D, and V-E, keeping all 31 models unmasked with contrast-adaptive
    Wilcoxon `*` (p<0.05) and `**` (p<0.001).
    """
    if curated_dims is None:
        curated_dims = COMPACT_6_REGIME_DIMS
    df_s_val, df_h_val = _align_regime_frames(
        ssdd["df_model_regime"], hrsid["df_model_regime"], curated_dims=curated_dims
    )
    df_s_p, df_h_p = _align_regime_frames(
        ssdd["df_model_regime_p"], hrsid["df_model_regime_p"], curated_dims=curated_dims
    )
    if len(df_s_val) == 0 or len(df_h_val) == 0:
        print("[WARN] Skipping Fig. 6: no aligned regime bins found.")
        return

    meta_skip = {"Dimension", "Regime_Bin", "n", "Pct", "Consensus_b", "DIF_Std", "Friedman_p"}
    s_model_cols = {c.lower(): c for c in df_s_val.columns if c not in meta_skip}
    h_model_cols = {c.lower(): c for c in df_h_val.columns if c not in meta_skip}
    shared_lower = sorted(set(s_model_cols.keys()) & set(h_model_cols.keys()))

    fam_order_idx = {f: i for i, f in enumerate(DEFAULT_FAMILY_ORDER)}

    def _model_sort_key(m_lower: str) -> tuple[int, int, str]:
        _, meta = get_arch_info(m_lower)
        return (fam_order_idx.get(meta["family"], 99), int(meta["size_sort"]), m_lower)

    ordered_lower = sorted(shared_lower, key=_model_sort_key)
    ordered_s_cols = [s_model_cols[m] for m in ordered_lower]
    ordered_h_cols = [h_model_cols[m] for m in ordered_lower]
    size_letters = [get_arch_info(m)[1]["letter"] for m in ordered_lower]
    fam_per_col = [get_arch_info(m)[1]["family"] for m in ordered_lower]

    family_spans: list[tuple[str, int, int]] = []
    start_idx = 0
    for idx_c in range(1, len(fam_per_col) + 1):
        if idx_c == len(fam_per_col) or fam_per_col[idx_c] != fam_per_col[start_idx]:
            family_spans.append((fam_per_col[start_idx], start_idx, idx_c - 1))
            start_idx = idx_c

    mat_s = df_s_val[ordered_s_cols].to_numpy(dtype=float)
    pmat_s = df_s_p[ordered_s_cols].to_numpy(dtype=float)
    mat_h = df_h_val[ordered_h_cols].to_numpy(dtype=float)
    pmat_h = df_h_p[ordered_h_cols].to_numpy(dtype=float)

    disp_s = np.ma.masked_invalid(mat_s)
    disp_h = np.ma.masked_invalid(mat_h)
    vmax_s = float(max(0.18, np.percentile(np.abs(mat_s[np.isfinite(mat_s)]), 96)))
    vmax_h = float(max(0.08, np.percentile(np.abs(mat_h[np.isfinite(mat_h)]), 96)))

    cmap_div = plt.get_cmap("RdBu_r").copy()
    cmap_div.set_bad(color="#f0f0f0")

    n_rows = len(df_s_val)
    n_cols = len(ordered_lower)
    fig_h = max(5.6, 0.235 * n_rows + 1.55)
    fig, axes = plt.subplots(1, 2, figsize=(17.2, fig_h), sharey=True)

    nms_split_x = None
    for fam_name, c_start, _ in family_spans:
        if fam_name in NMS_FREE_FAMILIES:
            nms_split_x = c_start - 0.5
            break

    for ax, df_r, m_disp, m_raw, p_mat, vmax, panel_title in [
        (axes[0], df_s_val, disp_s, mat_s, pmat_s, vmax_s, "(a) SSDD: 31-Model Size-Resolved Equated DIF"),
        (axes[1], df_h_val, disp_h, mat_h, pmat_h, vmax_h, "(b) HRSID: 31-Model Size-Resolved Equated DIF"),
    ]:
        im = ax.imshow(m_disp, cmap=cmap_div, vmin=-vmax, vmax=vmax, aspect="auto", interpolation="nearest")

        for c_line in range(n_cols - 1):
            ax.axvline(c_line + 0.5, color="#e4e4e4", linewidth=0.35, zorder=2)
        for r_line in range(n_rows - 1):
            ax.axhline(r_line + 0.5, color="#eaeaea", linewidth=0.35, zorder=2)

        prev_dim = None
        for r_idx, row in df_r.iterrows():
            if prev_dim is not None and row["Dimension"] != prev_dim:
                ax.axhline(r_idx - 0.5, color="#1a1a1a", linewidth=1.25, zorder=4)
            prev_dim = row["Dimension"]

            for c_idx in range(n_cols):
                val = m_raw[r_idx, c_idx]
                pval = p_mat[r_idx, c_idx]
                if not np.isfinite(val) or not np.isfinite(pval) or pval >= 0.05:
                    continue
                marker = "**" if pval < 0.001 else "*"
                fsize = 5.2 if pval < 0.001 else 6.2
                txt_col = "white" if abs(val) > 0.52 * vmax else "#111111"
                ax.text(c_idx, r_idx + 0.10, marker, ha="center", va="center", color=txt_col, fontsize=fsize, fontweight="bold", zorder=6)

        for span_idx, (fam_name, c_start, c_end) in enumerate(family_spans):
            if span_idx > 0:
                x_div = c_start - 0.5
                if nms_split_x is not None and abs(x_div - nms_split_x) < 1e-6:
                    ax.axvline(x_div, color="#000000", linewidth=2.0, linestyle="--", zorder=5)
                else:
                    ax.axvline(x_div, color="#222222", linewidth=1.15, zorder=4)

            mid_x = 0.5 * (c_start + c_end)
            ax.text(
                mid_x, -0.055, fam_name,
                transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=8.3, fontweight="bold",
                color=DEFAULT_FAMILY_COLORS.get(fam_name, "#111111"),
            )

        if nms_split_x is not None:
            ax.text(
                0.5 * (nms_split_x - 0.5), 1.015, "NMS-Based (Increasing Size →)",
                transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=7.6, style="italic", color="#333333",
            )
            ax.text(
                0.5 * (nms_split_x + 0.5 + n_cols - 1), 1.015, "NMS-Free (Size →)",
                transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=7.6, style="italic", color="#b22222",
            )

        ax.set_xticks(np.arange(n_cols))
        ax.set_xticklabels(size_letters, fontsize=7.2, fontweight="bold")
        ax.tick_params(axis="x", which="major", pad=2, length=2.2)
        ax.set_title(panel_title, fontweight="bold", pad=16)

        cbar = fig.colorbar(im, ax=ax, fraction=0.028, pad=0.022)
        cbar.set_label(r"Equated DIF ($\Delta \tilde{b}_{i,m}$)", fontsize=8.3, labelpad=4)
        cbar.ax.tick_params(labelsize=7.8)

    axes[0].set_yticks(np.arange(n_rows))
    axes[0].set_yticklabels(df_s_val["Regime_Bin"].tolist(), fontsize=8.1)

    fig.subplots_adjust(left=0.165, right=0.955, top=0.895, bottom=0.115, wspace=0.24)
    _save_fig_dual(fig, fig_dir, "fig6_size_resolved_model_dif")


# =============================================================================
# MAIN FIGURE 7: 3x3 COMBINED CLOSED-LOOP VALIDATION & CROSS-DOMAIN OOD
# =============================================================================
def plot_closed_loop_and_ood_combined(ssdd_cl: dict, hrsid_cl: dict, fig_dir: Path) -> None:
    """
    3x3 Composite:
      Row 1 (SSDD In-Domain):  (a) Test mAP50(t) | (b) Anchored theta(t) | (c) Hard-20% Peak-theta Rec@0.50
      Row 2 (HRSID In-Domain): (d) Test mAP50(t) | (e) Anchored theta(t) | (f) Hard-20% Peak-theta Rec@0.50
      Row 3 (Cross-Domain):    (g) SSDD -> HRSID | (h) HRSID -> SSDD     | (i) LS-SSDD Mirror Flip
    """
    fig, axes = plt.subplots(3, 3, figsize=(16.0, 9.7))
    in_letters = [["a", "b", "c"], ["d", "e", "f"]]

    # --- Rows 1 & 2: In-Domain Closed-Loop Validation (SSDD & HRSID) ---
    for r_i, (ds_lbl, bundle, map_ylim) in enumerate([
        ("SSDD", ssdd_cl, (0.72, 1.005)),
        ("HRSID", hrsid_cl, (0.50, 0.965)),
    ]):
        ax_m, ax_t, ax_bar = axes[r_i]
        trajs = bundle["trajs"]
        t2 = bundle["t2"]

        for arch in DEFAULT_NANO_ARCHS:
            if arch not in trajs:
                continue
            tr = trajs[arch]
            col = DEFAULT_FAMILY_COLORS[arch[:-1]]
            mb = pd.Series(tr["map_base"]).rolling(9, min_periods=1, center=True).mean()
            mi = pd.Series(tr["map_irt"]).rolling(9, min_periods=1, center=True).mean()
            tb = pd.Series(tr["theta_base"]).rolling(9, min_periods=1, center=True).mean()
            ti = pd.Series(tr["theta_irt"]).rolling(9, min_periods=1, center=True).mean()

            ax_m.plot(tr["ep_base"], mb, color=col, linestyle="--", alpha=0.45, linewidth=1.2)
            ax_m.plot(tr["ep_irt"], mi, color=col, linestyle="-", linewidth=1.85, label=arch)
            ax_t.plot(tr["ep_irt"], tb, color=col, linestyle="--", alpha=0.45, linewidth=1.2)
            ax_t.plot(tr["ep_irt"], ti, color=col, linestyle="-", linewidth=1.85, label=arch)

        for ax_cur in (ax_m, ax_t):
            ax_cur.axvline(150, color="#555555", linestyle="-.", alpha=0.48, linewidth=0.9)
            ax_cur.grid(True, linestyle=":", alpha=0.50)
            ax_cur.set_xlim(0, 499)
            if r_i == 1:
                ax_cur.set_xlabel("Training Epoch")

        ax_m.set_ylim(*map_ylim)
        ax_m.set_ylabel(rf"{ds_lbl} Test $\mathrm{{mAP}}_{{50}}$")
        ax_m.set_title(rf"({in_letters[r_i][0]}) {ds_lbl} Test $\mathrm{{mAP}}_{{50}}(t)$", fontweight="bold", pad=5)

        ax_t.set_ylabel(r"Anchored Ability $\theta(t)$")
        ax_t.set_title(rf"({in_letters[r_i][1]}) {ds_lbl} Anchored Ability $\theta(t)$", fontweight="bold", pad=5)

        # Hardest-20% Peak-theta Operational Recall@0.50
        hard_df = t2[t2["Test_Regime"] == "Hardest 20% Ships"].set_index("Architecture")
        archs_avail = [a for a in DEFAULT_NANO_ARCHS if a in hard_df.index]
        x_idx = np.arange(len(archs_avail))
        bw = 0.35
        rb = [float(hard_df.loc[a, "Peak_Theta_Rec50_Base (%)"]) for a in archs_avail]
        ri = [float(hard_df.loc[a, "Peak_Theta_Rec50_IRT (%)"]) for a in archs_avail]
        b_cols = [DEFAULT_FAMILY_COLORS[a[:-1]] for a in archs_avail]

        ax_bar.bar(
            x_idx - bw / 2, rb, width=bw, color=b_cols, alpha=0.38,
            edgecolor="black", linewidth=0.65, hatch="//", label="Standard",
        )
        bars_i = ax_bar.bar(
            x_idx + bw / 2, ri, width=bw, color=b_cols, alpha=0.92,
            edgecolor="black", linewidth=0.75, label="IRT-Weighted",
        )
        for j, bar in enumerate(bars_i):
            dpp = ri[j] - rb[j]
            ax_bar.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + (1.5 if ds_lbl == "SSDD" else 1.1),
                f"{dpp:+.1f}",
                ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#0b6e28",
            )

        ax_bar.set_xticks(x_idx)
        ax_bar.set_xticklabels(archs_avail, fontweight="bold", rotation=14, ha="right", fontsize=7.8)
        ax_bar.set_ylabel(r"Hard-20% Rec@0.50 (%)")
        ax_bar.set_ylim(0, 112.0 if ds_lbl == "SSDD" else max(60.0, max(ri) + 12.0))
        ax_bar.set_title(rf"({in_letters[r_i][2]}) {ds_lbl} Hard-20% Peak-$\theta$ Recall", fontweight="bold", pad=5)
        ax_bar.grid(True, axis="y", linestyle=":", alpha=0.50)
        if r_i == 0:
            ax_bar.legend(loc="lower right", frameon=True, fontsize=7.2)

    # --- Row 3: Cross-Domain OOD Generalization (SSDD->HRSID, HRSID->SSDD, LS-SSDD Mirror Flip) ---
    t6_s, t6_h = ssdd_cl["t6"], hrsid_cl["t6"]

    def _subset_ood(df_t6: pd.DataFrame, target_ds: str) -> pd.DataFrame:
        sub = df_t6[df_t6["Target_OOD_Test"].str.upper() == target_ds.upper()].set_index("Architecture")
        return sub.reindex([a for a in DEFAULT_NANO_ARCHS if a in sub.index])

    s_to_h = _subset_ood(t6_s, "HRSID")
    h_to_s = _subset_ood(t6_h, "SSDD")
    s_to_ls = _subset_ood(t6_s, "LS-SSDD")
    h_to_ls = _subset_ood(t6_h, "LS-SSDD")

    for ax_ood, df_sub, title_o, ylabel_o, ylim_o, src_tag in [
        (axes[2, 0], s_to_h, r"(g) OOD: SSDD $\rightarrow$ HRSID", r"HRSID Test $\mathrm{mAP}_{50}$ (%)", (44.0, 78.5), "SSDD"),
        (axes[2, 1], h_to_s, r"(h) OOD: HRSID $\rightarrow$ SSDD", r"SSDD Test $\mathrm{mAP}_{50}$ (%)", (48.0, 84.5), "HRSID"),
    ]:
        archs = list(df_sub.index)
        x = np.arange(len(archs))
        bw = 0.35
        pb = 100.0 * df_sub["Peak_OOD_mAP50_Base"].to_numpy(dtype=float)
        pi = 100.0 * df_sub["Peak_OOD_mAP50_IRT"].to_numpy(dtype=float)
        mb = 100.0 * df_sub["OOD_mAP50_at_SrcPeakmAP_Base"].to_numpy(dtype=float)
        mi = 100.0 * df_sub["OOD_mAP50_at_SrcPeakmAP_IRT"].to_numpy(dtype=float)
        cols = [DEFAULT_FAMILY_COLORS[a[:-1]] for a in archs]

        ax_ood.bar(
            x - bw / 2, pb, width=bw, color=cols, alpha=0.38,
            edgecolor="black", linewidth=0.65, hatch="//", label=f"Std. {src_tag} (Peak OOD)",
        )
        bars_i = ax_ood.bar(
            x + bw / 2, pi, width=bw, color=cols, alpha=0.92,
            edgecolor="black", linewidth=0.75, label=f"{src_tag}_IRT (Peak OOD)",
        )
        ax_ood.scatter(
            x - bw / 2, mb, marker="D", s=26, facecolor="white",
            edgecolor="black", linewidth=0.9, zorder=5, label=r"Zero-Leak @ SrcPeak$\mathrm{mAP}$",
        )
        ax_ood.scatter(
            x + bw / 2, mi, marker="D", s=26, facecolor="white",
            edgecolor="black", linewidth=0.9, zorder=5,
        )
        for j, bar in enumerate(bars_i):
            dpp = pi[j] - pb[j]
            ax_ood.text(
                bar.get_x() + bar.get_width() / 2.0,
                max(bar.get_height(), mi[j]) + 0.8,
                f"{dpp:+.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold",
                color="#0b6e28" if dpp >= 0 else "#b22222",
            )
        ax_ood.set_xticks(x)
        ax_ood.set_xticklabels(archs, fontweight="bold", rotation=14, ha="right", fontsize=7.8)
        ax_ood.set_ylabel(ylabel_o)
        ax_ood.set_ylim(*ylim_o)
        ax_ood.set_title(title_o, fontweight="bold", pad=5)
        ax_ood.grid(True, axis="y", linestyle=":", alpha=0.50)
        ax_ood.legend(loc="lower right", frameon=True, fontsize=6.7)

    # Panel (i): The LS-SSDD Mirror Flip
    ax_f = axes[2, 2]
    x = np.arange(len(DEFAULT_NANO_ARCHS))
    bw = 0.36
    dmap_s2ls = 100.0 * (s_to_ls["Peak_OOD_mAP50_IRT"].to_numpy(dtype=float) - s_to_ls["Peak_OOD_mAP50_Base"].to_numpy(dtype=float))
    dmap_h2ls = 100.0 * (h_to_ls["Peak_OOD_mAP50_IRT"].to_numpy(dtype=float) - h_to_ls["Peak_OOD_mAP50_Base"].to_numpy(dtype=float))
    df1_s2ls = 100.0 * (s_to_ls["Peak_OOD_F1_IRT"].to_numpy(dtype=float) - s_to_ls["Peak_OOD_F1_Base"].to_numpy(dtype=float))
    df1_h2ls = 100.0 * (h_to_ls["Peak_OOD_F1_IRT"].to_numpy(dtype=float) - h_to_ls["Peak_OOD_F1_Base"].to_numpy(dtype=float))

    ax_f.axhline(0.0, color="black", linewidth=0.90)
    bf1 = ax_f.bar(
        x - bw / 2, dmap_s2ls, width=bw, color="#d95f02", alpha=0.82,
        edgecolor="black", linewidth=0.65, label=r"SSDD\_IRT $\Delta\mathrm{mAP}_{50}$ (No Tiny Wt.)",
    )
    bf2 = ax_f.bar(
        x + bw / 2, dmap_h2ls, width=bw, color="#1f77b4", alpha=0.90,
        edgecolor="black", linewidth=0.65, label=r"HRSID\_IRT $\Delta\mathrm{mAP}_{50}$ (Tiny Up-Wt.)",
    )
    ax_f.scatter(
        x - bw / 2, df1_s2ls, marker="o", s=30, facecolor="#fff5eb",
        edgecolor="#8c2d04", linewidth=1.1, zorder=5, label=r"SSDD\_IRT $\Delta$ Peak $F_1$",
    )
    ax_f.scatter(
        x + bw / 2, df1_h2ls, marker="o", s=30, facecolor="#deebf7",
        edgecolor="#084594", linewidth=1.1, zorder=5, label=r"HRSID\_IRT $\Delta$ Peak $F_1$ (6/6 > 0)",
    )
    for bars_grp in (bf1, bf2):
        for bar in bars_grp:
            h_v = bar.get_height()
            va_m = "bottom" if h_v >= 0 else "top"
            dy = 0.28 if h_v >= 0 else -0.28
            ax_f.text(bar.get_x() + bar.get_width() / 2.0, h_v + dy, f"{h_v:+.1f}", ha="center", va=va_m, fontsize=7.1, fontweight="bold")

    ax_f.set_xticks(x)
    ax_f.set_xticklabels(DEFAULT_NANO_ARCHS, fontweight="bold", rotation=14, ha="right", fontsize=7.8)
    ax_f.set_ylabel(r"LS-SSDD Change (IRT $-$ Std, pp)")
    ax_f.set_ylim(-11.4, 7.6)
    ax_f.set_title("(i) LS-SSDD Mirror Flip: Regime Alignment", fontweight="bold", pad=5)
    ax_f.grid(True, axis="y", linestyle=":", alpha=0.50)
    ax_f.legend(loc="lower left", frameon=True, fontsize=6.5, ncol=1)

    # Unified top legend for the 6 Nano/Tiny models + line styles
    handles, labels = [], []
    for arch in DEFAULT_NANO_ARCHS:
        handles.append(plt.Line2D([0], [0], color=DEFAULT_FAMILY_COLORS[arch[:-1]], linewidth=2.1))
        labels.append(arch)
    handles.append(plt.Line2D([0], [0], color="#444444", linestyle="--", linewidth=1.35))
    labels.append("Standard (Dashed)")
    handles.append(plt.Line2D([0], [0], color="#444444", linestyle="-", linewidth=1.95))
    labels.append("IRT-Weighted (Solid)")

    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.992), ncol=8, frameon=True, fontsize=8.0)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.948], h_pad=1.05, w_pad=0.95)
    _save_fig_dual(fig, fig_dir, "fig7_closed_loop_and_ood_combined")


# =============================================================================
# SUPPLEMENTARY FIGURES S5 & S6: CONTRASTING CHARACTERISTICS ICCs
# =============================================================================
def plot_contrasting_characteristics_iccs(
    ds: dict,
    fig_dir: Path,
    rep_models: list[str] | None = None,
    suffix: str | None = None,
    fignum: str | None = None,
):
    """
    4x2 Grid: Contrasting Physical Characteristic Pairs with 6-Family Nano/Tiny 4PL ICCs
    & Embedded SAR Target Insets:
      Row 1: High vs. Low CFAR CNR (Speckle Contrast)
      Row 2: Scale — Small Sweet Spot (256–1024 px²) vs. Large Fragmented Hull (>4096 px²)
      Row 3: Orientation — Diagonal (|sin 2φ| > 0.85) vs. Axis-Aligned (|sin 2φ| < 0.35)
      Row 4: Spatial Crowding — Isolated Offshore (C = 0) vs. Dense Inshore Crowd (C > 2.0)
    """
    if fignum is None:
        fignum = "Supp_Fig"
    if rep_models is None:
        nano_lineup = DEFAULT_NANO_ARCHS
        rep_models = [m for m in nano_lineup if m in ds["params"]]
        if len(rep_models) < 4:
            rep_models = list(ds["params"].keys())[:6]

    df_t = ds["df_full_test"].copy()
    if len(df_t) < 20:
        return

    loc_l = df_t["location_type"].astype(str).str.lower() if "location_type" in df_t.columns else pd.Series("offshore", index=df_t.index)

    used_ids: set[str] = set()

    def pick_target(sub_df: pd.DataFrame, sort_col: str, quantile: float, ascending: bool = True) -> pd.Series:
        pool = sub_df[~sub_df["id"].isin(used_ids)].sort_values(sort_col, ascending=ascending)
        if len(pool) == 0:
            pool = sub_df.sort_values(sort_col, ascending=ascending)
        idx_pick = int(np.clip(round(quantile * (len(pool) - 1)), 0, len(pool) - 1))
        chosen = pool.iloc[idx_pick]
        used_ids.add(str(chosen["id"]))
        return chosen

    def _pick_first(cand: pd.DataFrame, sort_col: str, asc: bool = True) -> pd.Series:
        sub = cand[~cand["id"].astype(str).isin(used_ids)].sort_values(sort_col, ascending=asc)
        r = sub.iloc[0] if len(sub) > 0 else df_t[~df_t["id"].astype(str).isin(used_ids)].sort_values(sort_col, ascending=asc).iloc[0]
        used_ids.add(str(r["id"]))
        return r

    mid_sized = df_t[(df_t["seg_area"] >= 256.0) & (df_t["seg_area"] <= 1600.0)]
    if len(mid_sized) < 12:
        mid_sized = df_t

    suffix_l = (suffix or ds["name"]).strip().lower()
    mid_sized_off = mid_sized[mid_sized["location_type"].astype(str).str.lower() == "offshore"]
    df_t_off = df_t[loc_l == "offshore"]

    # Row 1: High vs. Low CFAR CNR
    # (a) Isolated High-Contrast Offshore Benchmark
    c_a = mid_sized_off
    if suffix_l == 'ssdd':
        c_a = c_a[c_a["seg_CNR"]>13.50]
    if suffix_l == 'hrsid':
        c_a = c_a[c_a["seg_CNR"] > 8.7]
        c_a = c_a[c_a["seg_CNR"] < 9]
    high_cnr = _pick_first(c_a if len(c_a) > 0 else df_t, "seg_CNR", asc=False)


    # (b) Low Contrast in Sea Speckle
    c_b = mid_sized_off
    if suffix_l == 'ssdd':
        c_b = c_b[c_b["seg_CNR"] < 2.22]
        c_b = c_b[c_b["seg_CNR"] > 2.20]
    if suffix_l == 'hrsid':
        c_b = df_t_off
        c_b = c_b[c_b["seg_CNR"] < 1.591]
        c_b = c_b[c_b["seg_CNR"] > 1.587]

    low_cnr = _pick_first(c_b if len(c_b) > 0 else mid_sized, "seg_CNR", asc=False)

    # Row 2: Small Sweet Spot vs. Large Fragmented Hull (>4096 px²)
    small_pool = df_t[(df_t["seg_area"] >= 300.0) & (df_t["seg_area"] <= 950.0)]
    large_pool = df_t[df_t["seg_area"] >= 4096.0]
    small_sweet = pick_target(small_pool if len(small_pool) > 5 else df_t, "Consensus_Equated_b", 0.30)
    large_frag = pick_target(large_pool if len(large_pool) > 3 else df_t, "Consensus_Equated_b", 0.85)

    # Row 3: Diagonal vs. Axis-Aligned (obliqueness_sin2phi)
    if "obliqueness_sin2phi" in df_t.columns and df_t["obliqueness_sin2phi"].notna().sum() > 10:
        diag_pool = df_t[df_t["obliqueness_sin2phi"] >= 0.85]
        axis_pool = df_t[df_t["obliqueness_sin2phi"] <= 0.30]
        diag_row = pick_target(diag_pool if len(diag_pool) > 5 else df_t, "Consensus_Equated_b", 0.35)
        axis_row = pick_target(axis_pool if len(axis_pool) > 5 else df_t, "Consensus_Equated_b", 0.82)
    else:
        diag_row = pick_target(df_t, "rotated_bbox_aspect", 0.15)
        axis_row = pick_target(df_t, "rotated_bbox_aspect", 0.88)

    # Row 4: Isolated Offshore (C = 0) vs. Dense Inshore Crowd (C > 2.0)
    if "local_crowding_index" in df_t.columns:
        iso_pool = df_t[(df_t["location_type"].str.lower() == "offshore") & (df_t["local_crowding_index"] <= 1e-6)]
        crowd_pool = df_t[(df_t["location_type"].str.lower() == "inshore") & (df_t["local_crowding_index"] >= 2.0)]
    else:
        iso_pool = df_t[df_t["location_type"].str.lower() == "offshore"]
        crowd_pool = df_t[df_t["location_type"].str.lower() == "inshore"]
    iso_row = pick_target(iso_pool if len(iso_pool) > 5 else df_t, "Consensus_Equated_b", 0.30)
    crowd_row = pick_target(crowd_pool if len(crowd_pool) > 5 else df_t, "Equated_DIF_b_Std", 0.88)

    pairs = [
        (high_cnr, f"(a) High CFAR Contrast ({high_cnr['id']})", f"CNR={high_cnr['seg_CNR']:.1f} | $\\tilde{{b}}$={high_cnr['Consensus_Equated_b']:+.2f}"),
        (low_cnr, f"(b) Low Contrast in Speckle ({low_cnr['id']})", f"CNR={low_cnr['seg_CNR']:.1f} | $\\tilde{{b}}$={low_cnr['Consensus_Equated_b']:+.2f}"),
        (small_sweet, f"(c) Modal 'Small' Sweet Spot ({small_sweet['id']})", f"Area={small_sweet['seg_area']:.0f}px² | $\\tilde{{b}}$={small_sweet['Consensus_Equated_b']:+.2f}"),
        (large_frag, f"(d) Rare Large Fragmented Hull ({large_frag['id']})", f"Area={large_frag['seg_area']:.0f}px² | $\\tilde{{b}}$={large_frag['Consensus_Equated_b']:+.2f}"),
        (diag_row, f"(e) Diagonal Orientation ({diag_row['id']})", f"$|\\sin 2\\phi|$={diag_row.get('obliqueness_sin2phi', 0):.2f} | $\\tilde{{b}}$={diag_row['Consensus_Equated_b']:+.2f}"),
        (axis_row, f"(f) Axis-Aligned Orientation ({axis_row['id']})", f"$|\\sin 2\\phi|$={axis_row.get('obliqueness_sin2phi', 0):.2f} | $\\tilde{{b}}$={axis_row['Consensus_Equated_b']:+.2f}"),
        (iso_row, f"(g) Isolated Offshore Ship ({iso_row['id']})", f"C={iso_row.get('local_crowding_index', 0):.2f} | $\\tilde{{b}}$={iso_row['Consensus_Equated_b']:+.2f}"),
        (crowd_row, f"(h) Dense Crowded Port Ship ({crowd_row['id']})", f"C={crowd_row.get('local_crowding_index', 0):.1f} | $\\tilde{{b}}$={crowd_row['Consensus_Equated_b']:+.2f}"),
    ]

    fig, axes = plt.subplots(4, 2, figsize=(13.5, 15.8), sharex=True, sharey=True)
    axes_flat = axes.flatten()
    theta_x = np.linspace(-4.2, 2.4, 400) if ds["name"] == "HRSID" else np.linspace(-3.5, 2.2, 400)

    for idx, (ship_row, panel_title, badge_text) in enumerate(pairs):
        ax = axes_flat[idx]
        ship_id = ship_row["id"]
        left_vals = []

        for m_name in rep_models:
            df_p = ds["params"][m_name]
            row_m = df_p[df_p["id"] == ship_id]
            if len(row_m) == 0:
                continue
            r = row_m.iloc[0]
            a, b, c, d = float(r["CIRT_Discrimination_a"]), float(r["CIRT_Logit_Difficulty_b"]), float(r["CIRT_Guessing_Floor_c"]), float(r["CIRT_Ceiling_d"])
            _, meta = get_arch_info(m_name)
            fam = meta["family"]
            ls = "--" if fam in NMS_FREE_FAMILIES else "-"
            y_curve = continuous_logistic_4pl(theta_x, a, b, c, d)
            left_vals.append(float(np.mean(y_curve[theta_x < -1.5])))
            ax.plot(theta_x, y_curve, color=DEFAULT_FAMILY_COLORS.get(fam, "#333333"), linestyle=ls, linewidth=1.9, label=f"{m_name} ($a$={a:.2f}, $b$={b:.2f})")

        place_low = (np.mean(left_vals) > 0.55) if left_vals else False
        add_sar_target_inset(ax, ship_row, ds["img_lookup"], badge_text, place_bottom_left=place_low)

        ax.set_title(panel_title, fontweight="bold", fontsize=10.2)
        ax.grid(True, linestyle=":", alpha=0.55)
        ax.set_ylim(-0.05, 1.08)
        ax.legend(loc="lower right", fontsize=7.4, frameon=True, framealpha=0.70)
        if idx in (6, 7):
            ax.set_xlabel(r"Latent Architectural Ability ($\theta$, Logit Scale)")
        if idx % 2 == 0:
            ax.set_ylabel(r"Predicted Confidence $\hat{P}_i(\theta)$")

    fig.suptitle(f"Contrasting Physical SAR Characteristics: Multi-Family 4PL ICCs & Target Insets ({ds['name']})", fontweight="bold", y=1.005)
    fig.tight_layout()
    out_stem = f"{fignum}_contrasting_characteristics_iccs_{suffix_l}"
    _save_fig_dual(fig, fig_dir, out_stem)


# =============================================================================
# SUPPLEMENTARY FIGURE S7: COMBINED SSDD + HRSID REGIME-STRATIFIED SHIFTS (2x2)
# =============================================================================
def plot_closed_loop_regime_shifts_combined(ssdd: dict, hrsid: dict, fig_dir: Path):
    """
    2x2 Dual-Dataset Composite aligned on the 9 shared SAR physical regimes:
      Row 1 (SSDD):  (a) Peak-Theta Recall@0.50 Change (pp)  | (b) Equated DIF Shift (* / **)
      Row 2 (HRSID): (c) Peak-Theta Recall@0.50 Change (pp)  | (d) Equated DIF Shift (* / **)
    """
    fig, axes = plt.subplots(2, 2, figsize=(14.8, 10.4), sharey="row")
    panel_letters = [["a", "b"], ["c", "d"]]

    for r_i, (ds_lbl, bundle) in enumerate([("SSDD", ssdd), ("HRSID", hrsid)]):
        ax_r, ax_d = axes[r_i]
        t2, t5 = bundle["t2"], bundle["t5"]

        regimes_avail = [rg for rg in REGIME_PLOT_LABELS.keys() if rg in set(t2["Test_Regime"])]
        mat_rec = np.full((len(regimes_avail), len(DEFAULT_NANO_ARCHS)), np.nan)
        mat_dif = np.full((len(regimes_avail), len(DEFAULT_NANO_ARCHS)), np.nan)
        mat_stars: list[list[str]] = [["" for _ in DEFAULT_NANO_ARCHS] for _ in regimes_avail]

        for ri, rg in enumerate(regimes_avail):
            for ci, arch in enumerate(DEFAULT_NANO_ARCHS):
                sub2 = t2[(t2["Architecture"] == arch) & (t2["Test_Regime"] == rg)]
                if len(sub2) > 0:
                    v_rec, _ = parse_val_and_stars(sub2["Delta_Theta_Rec50 (pp)"].iloc[0])
                    mat_rec[ri, ci] = v_rec
                sub5 = t5[(t5["Architecture"] == arch) & (t5["Test_Regime"] == rg)]
                if len(sub5) > 0:
                    v_dif, st = parse_val_and_stars(sub5["Delta_Eq_DIF"].iloc[0])
                    mat_dif[ri, ci] = v_dif
                    mat_stars[ri][ci] = st

        # Left column: Operational Recall@0.50 Change (pp)
        vmax_r = float(max(12.0, np.nanpercentile(np.abs(mat_rec), 96)))
        im_r = ax_r.imshow(mat_rec, cmap="RdYlGn", vmin=-vmax_r, vmax=vmax_r, aspect="auto")
        ax_r.set_xticks(np.arange(len(DEFAULT_NANO_ARCHS)))
        ax_r.set_xticklabels(DEFAULT_NANO_ARCHS, fontweight="bold", rotation=16, ha="right")
        ax_r.set_yticks(np.arange(len(regimes_avail)))
        ax_r.set_yticklabels([REGIME_PLOT_LABELS.get(rg, rg) for rg in regimes_avail], fontsize=8.6)
        ax_r.set_title(
            rf"({panel_letters[r_i][0]}) {ds_lbl}: Peak-$\theta$ Recall@$\tau=0.50$ Change (IRT $-$ Std, pp)",
            fontweight="bold", pad=8,
        )
        for ri in range(mat_rec.shape[0]):
            for ci in range(mat_rec.shape[1]):
                v = mat_rec[ri, ci]
                if np.isfinite(v):
                    tc = "white" if abs(v) > 0.60 * vmax_r else "black"
                    ax_r.text(ci, ri, f"{v:+.1f}", ha="center", va="center", color=tc, fontsize=7.9, fontweight="bold")
        cbar_r = fig.colorbar(im_r, ax=ax_r, fraction=0.042, pad=0.025)
        cbar_r.set_label("Recall@0.50 Gain (pp; Green = Better)", fontsize=8.2)

        # Right column: Equated DIF Shift (IRT - Std)
        vmax_d = float(max(0.15, np.nanpercentile(np.abs(mat_dif), 96)))
        im_d = ax_d.imshow(mat_dif, cmap="RdBu_r", vmin=-vmax_d, vmax=vmax_d, aspect="auto")
        ax_d.set_xticks(np.arange(len(DEFAULT_NANO_ARCHS)))
        ax_d.set_xticklabels(DEFAULT_NANO_ARCHS, fontweight="bold", rotation=16, ha="right")
        ax_d.set_title(
            rf"({panel_letters[r_i][1]}) {ds_lbl}: Equated DIF Shift ($\Delta\tilde{{b}}_{{\mathrm{{IRT}}}} - \Delta\tilde{{b}}_{{\mathrm{{Std}}}}$; Blue = Easier)",
            fontweight="bold", pad=8,
        )
        for ri in range(mat_dif.shape[0]):
            for ci in range(mat_dif.shape[1]):
                v = mat_dif[ri, ci]
                if np.isfinite(v):
                    tc = "white" if abs(v) > 0.56 * vmax_d else "black"
                    ax_d.text(
                        ci, ri, f"{v:+.2f}{mat_stars[ri][ci]}",
                        ha="center", va="center", color=tc, fontsize=7.7, fontweight="bold",
                    )
        cbar_d = fig.colorbar(im_d, ax=ax_d, fraction=0.042, pad=0.025)
        cbar_d.set_label(r"$\Delta \mathrm{DIF}$ (Blue = Reduced Difficulty)", fontsize=8.2)

    fig.suptitle(
        "Physics & FPN-Stride Regime-Stratified Impact of IRT-Weighted Training: SSDD vs. HRSID Unseen Test Splits\n"
        r"(Wilcoxon Signed-Rank Test on $\Delta\mathrm{DIF}$: * $p < 0.05$, ** $p < 0.001$)",
        fontweight="bold", fontsize=11.6, y=0.985,
    )
    fig.subplots_adjust(left=0.19, right=0.96, top=0.905, bottom=0.07, wspace=0.22, hspace=0.28)
    _save_fig_dual(fig, fig_dir, "figS7_closed_loop_regime_shifts_combined")


# =============================================================================
# SUPPLEMENTARY FIGURE S8: 4x2 ADDITIONAL CLOSED-LOOP TRAJECTORIES
# =============================================================================
def _load_baseline_hard20_conf_curves(
    bundle_base: dict,
    ds_name: str,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """
    Fast column-projected reader returning baseline Hardest-20% mean confidence curves for
    the 6 Nano/Tiny models using pyarrow memory-mapped IPC projection (<2s), with a clean
    fallback to pandas if direct schema inspection fails.
    """
    feather_path = DATA_DIR / f"{ds_name.lower()}_ground_truths_discount_logit_sdt.feather"
    if not feather_path.is_file():
        print(f"  [WARN] Baseline discounted feather not found for {ds_name}; skipping dashed Hard-20% curves.")
        return {}

    try:
        import pyarrow as pa
        import pyarrow.feather as paf
        import pyarrow.ipc as pa_ipc

        # Pass a PyArrow memory-mapped file directly (avoids Python BufferedReader TypeError/ArrowInvalid)
        try:
            with pa.memory_map(str(feather_path), "r") as source:
                schema_names = list(pa_ipc.open_file(source).schema.names)
        except Exception:
            schema_names = list(paf.read_table(feather_path).schema.names)

        ds_l = ds_name.lower()
        arch_cols: dict[str, list[tuple[int, str]]] = {a: [] for a in DEFAULT_NANO_ARCHS}
        for col in schema_names:
            cl = col.lower()
            if "_irt" in cl:
                continue
            for arch in DEFAULT_NANO_ARCHS:
                variants = [arch.lower()]
                matched = False
                for v in variants:
                    m = re.match(rf"^{re.escape(v)}_{re.escape(ds_l)}_epoch(\d+)$", cl)
                    if m:
                        arch_cols[arch].append((int(m.group(1)), col))
                        matched = True
                        break
                if matched:
                    break

        meta_candidates = ("id", "__index_level_0__", "image_fname", "split", "norm_bbox", "gt_bbox")
        keep_meta = [c for c in meta_candidates if c in schema_names]
        keep_cols = list(keep_meta)
        for arch in DEFAULT_NANO_ARCHS:
            arch_cols[arch].sort(key=lambda x: x[0])
            keep_cols.extend([c for _, c in arch_cols[arch]])

        if len(keep_cols) <= len(keep_meta):
            print(f"  [WARN] No matching Nano epoch columns found in {feather_path.name}.")
            return {}

        df_sub = paf.read_table(feather_path, columns=keep_cols).to_pandas()

        # Reconstruct canonical deterministic IDs if 'id' column is not explicitly stored
        if "id" not in df_sub.columns:
            if "__index_level_0__" in df_sub.columns and str(df_sub["__index_level_0__"].iloc[0]).upper().startswith(ds_name.upper()):
                df_sub = df_sub.rename(columns={"__index_level_0__": "id"})
            elif "image_fname" in df_sub.columns and ("norm_bbox" in df_sub.columns or "gt_bbox" in df_sub.columns):
                df_sub = generate_deterministic_id(df_sub, ds_name).reset_index()

        df_t = bundle_base["df_full_test"]
        b_eq = df_t["Consensus_Equated_b"].to_numpy(dtype=float)
        hard_ids = set(df_t.loc[b_eq >= np.nanquantile(b_eq, 0.80), "id"].astype(str))

        if "id" in df_sub.columns:
            df_hard = df_sub[df_sub["id"].astype(str).isin(hard_ids)]
        else:
            df_test_only = df_sub[df_sub["split"].astype(str).str.lower() == "test"].reset_index(drop=True)
            if len(df_test_only) != len(df_t):
                print(f"  [WARN] Row alignment mismatch in {feather_path.name} ({len(df_test_only)} vs {len(df_t)}).")
                return {}
            df_hard = df_test_only.loc[b_eq >= np.nanquantile(b_eq, 0.80)]

        if df_hard.empty:
            print(f"  [WARN] Zero Hard-20% ID matches found in {feather_path.name}.")
            return {}

        out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for arch in DEFAULT_NANO_ARCHS:
            if not arch_cols[arch]:
                continue
            eps = np.array([e for e, _ in arch_cols[arch]], dtype=int)
            cols = [c for _, c in arch_cols[arch]]
            vals = df_hard[cols].fillna(0.0).to_numpy(dtype=float).mean(axis=0)
            out[arch] = (eps, vals)

        return out
    except Exception as exc:
        print(f"  [WARN] Baseline Hard-20% confidence read failed for {ds_name}: {exc}")
        return {}


def plot_closed_loop_additional_trajectories(
    ssdd_base: dict,
    hrsid_base: dict,
    ssdd_cl: dict,
    hrsid_cl: dict,
    supp_fig_dir: Path,
) -> None:
    """
    Supplementary Fig. S8 (4x2 Grid — SSDD left column, HRSID right column; stretched +20% vertically):
      Row 1: Person-Fit Outfit MSE(t) [log scale] (mirrors Fig. 1(c),(f))
      Row 2: Mean Confidence on Hardest 20% Unseen Test Ships(t) (Std. dashed vs. IRT solid)
      Row 3: Cross-Benchmark OOD mAP50(t) (SSDD -> HRSID | HRSID -> SSDD)
      Row 4: Ultra-Tiny Sentinel-1 LS-SSDD OOD mAP50(t) (SSDD -> LS-SSDD | HRSID -> LS-SSDD)
    """
    # Stretched ~20% taller vertically (15.2 vs. 12.6) for generous SI legibility
    fig, axes = plt.subplots(4, 2, figsize=(14.4, 15.2), sharex=True)
    letters = [["a", "b"], ["c", "d"], ["e", "f"], ["g", "h"]]

    col_specs = [
        (0, "SSDD", "SSDD_IRT", "HRSID", ssdd_base, ssdd_cl),
        (1, "HRSID", "HRSID_IRT", "SSDD", hrsid_base, hrsid_cl),
    ]

    for c_i, ds_lbl, irt_tag, cross_ds, base_b, cl_b in col_specs:
        ax_out = axes[0, c_i]
        ax_h20 = axes[1, c_i]
        ax_x1 = axes[2, c_i]
        ax_ls = axes[3, c_i]

        base_hard20 = _load_baseline_hard20_conf_curves(base_b, ds_lbl)
        df_m_base = _load_metrics_csv_safe(DATA_DIR / f"yolo_trained_on_{ds_lbl.lower()}_checkpoint_metrics.csv")
        df_m_irt = _load_metrics_csv_safe(DATA_DIR / f"yolo_trained_on_{ds_lbl.lower()}_irt_checkpoint_metrics.csv")

        for arch in DEFAULT_NANO_ARCHS:
            tag = arch.lower()
            col = DEFAULT_FAMILY_COLORS[arch[:-1]]
            irt_ev_p = cl_b["cl_dir"] / f"cirt_model_evaluations_{tag}_irt.csv"
            base_ev_p = cl_b["cirt_dir"] / f"cirt_model_evaluations_{tag}.csv"

            # Row 1: Outfit MSE(t) & Row 2: Hard-20% Mean Confidence(t)
            if base_ev_p.is_file():
                df_eb = pd.read_csv(base_ev_p)
                df_eb["epoch"] = df_eb["Model_Name"].apply(lambda s: int(str(s).split("epoch")[-1]))
                df_eb = df_eb.sort_values("epoch")
                ob_sm = pd.Series(df_eb["Person_Fit_Outfit_MSE"].to_numpy(dtype=float)).rolling(9, min_periods=1, center=True).mean()
                ax_out.plot(df_eb["epoch"], ob_sm, color=col, linestyle="--", alpha=0.45, linewidth=1.25)

            if irt_ev_p.is_file():
                df_ei = pd.read_csv(irt_ev_p).sort_values("epoch")
                oi_sm = pd.Series(df_ei["Person_Fit_Outfit_MSE"].to_numpy(dtype=float)).rolling(9, min_periods=1, center=True).mean()
                ax_out.plot(df_ei["epoch"], oi_sm, color=col, linestyle="-", linewidth=1.85, label=arch)

                hi_sm = pd.Series(df_ei["Hard20_Mean_Confidence"].to_numpy(dtype=float)).rolling(9, min_periods=1, center=True).mean()
                ax_h20.plot(df_ei["epoch"], hi_sm, color=col, linestyle="-", linewidth=1.85, label=arch)

            if arch in base_hard20:
                ep_h, val_h = base_hard20[arch]
                hb_sm = pd.Series(val_h).rolling(9, min_periods=1, center=True).mean()
                ax_h20.plot(ep_h, hb_sm, color=col, linestyle="--", alpha=0.45, linewidth=1.25)

            # Rows 3 & 4: Cross-Domain OOD mAP50(t) from metrics CSVs
            ep_vec = np.arange(500, dtype=int)
            base_dummy_cols = [f"{tag}_{ds_lbl.lower()}_epoch{e}" for e in ep_vec]
            irt_dummy_cols = [f"{tag}_{irt_tag.lower()}_epoch{e}" for e in ep_vec]

            for ax_ood, tgt_ood in [(ax_x1, cross_ds), (ax_ls, "LS-SSDD")]:
                mb = lookup_metric_series(df_m_base, base_dummy_cols, arch, analyze=ds_lbl, metric_prefix="mAP50", target_dataset=tgt_ood)
                mi = lookup_metric_series(df_m_irt, irt_dummy_cols, arch, analyze=irt_tag, metric_prefix="mAP50", target_dataset=tgt_ood)
                if not np.all(np.isnan(mb)):
                    ax_ood.plot(ep_vec, pd.Series(mb).rolling(9, min_periods=1, center=True).mean(), color=col, linestyle="--", alpha=0.45, linewidth=1.25)
                if not np.all(np.isnan(mi)):
                    ax_ood.plot(ep_vec, pd.Series(mi).rolling(9, min_periods=1, center=True).mean(), color=col, linestyle="-", linewidth=1.85, label=arch)

        ax_out.set_yscale("log")
        ax_out.set_ylabel("Person-Fit Outfit MSE (Log)")
        ax_out.set_title(f"({letters[0][c_i]}) {ds_lbl}: Person-Fit Outfit MSE$(t)$ (Std. vs. IRT)", fontweight="bold")

        ax_h20.set_ylabel("Mean Confidence (Hardest 20%)")
        ax_h20.set_ylim(0.0, 1.02)
        ax_h20.set_title(f"({letters[1][c_i]}) {ds_lbl}: Hardest-20% Mean Confidence$(t)$", fontweight="bold")

        ax_x1.set_ylabel(rf"Unseen {cross_ds} $\mathrm{{mAP}}_{{50}}$")
        ax_x1.set_title(rf"({letters[2][c_i]}) OOD Transfer: {ds_lbl} $\rightarrow$ {cross_ds} $\mathrm{{mAP}}_{{50}}(t)$", fontweight="bold")

        ax_ls.set_ylabel(r"Unseen LS-SSDD $\mathrm{mAP}_{50}$")
        ax_ls.set_xlabel("Training Epoch")
        ax_ls.set_title(rf"({letters[3][c_i]}) OOD Transfer: {ds_lbl} $\rightarrow$ LS-SSDD $\mathrm{{mAP}}_{{50}}(t)$", fontweight="bold")

        for ax_cur in (ax_out, ax_h20, ax_x1, ax_ls):
            ax_cur.axvline(150, color="#555555", linestyle="-.", alpha=0.48, linewidth=0.9)
            ax_cur.grid(True, linestyle=":", alpha=0.50)
            ax_cur.set_xlim(0, 499)

    handles, labels = [], []
    for arch in DEFAULT_NANO_ARCHS:
        handles.append(plt.Line2D([0], [0], color=DEFAULT_FAMILY_COLORS[arch[:-1]], linewidth=2.1))
        labels.append(arch)
    handles.append(plt.Line2D([0], [0], color="#444444", linestyle="--", linewidth=1.35))
    labels.append("Standard (Dashed)")
    handles.append(plt.Line2D([0], [0], color="#444444", linestyle="-", linewidth=1.95))
    labels.append("IRT-Weighted (Solid)")

    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.992), ncol=8, frameon=True, fontsize=8.1)
    fig.suptitle(
        "Supplementary Fig. S8: Additional Closed-Loop IRT Validation & Cross-Domain OOD Trajectories (SSDD vs. HRSID)",
        fontweight="bold", fontsize=11.6, y=1.012,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.964], h_pad=1.2, w_pad=1.0)
    _save_fig_dual(fig, supp_fig_dir, "figS8_closed_loop_additional_trajectories")


# =============================================================================
# MAIN ENTRYPOINT
# =============================================================================
def main() -> None:
    ssdd_cirt_dir = OUTPUT_DIR / "CIRT_logit_sdt_SSDD"
    hrsid_cirt_dir = OUTPUT_DIR / "CIRT_logit_sdt_HRSID"

    fig_dir = OUTPUT_DIR / "figures"

    fig_dir.mkdir(parents=True, exist_ok=True)

    ssdd_cl = load_closed_loop_bundle(ssdd_cirt_dir, analyze="SSDD")
    hrsid_cl = load_closed_loop_bundle(hrsid_cirt_dir, analyze="HRSID")

    ssdd_base = load_dataset_bundle(ssdd_cirt_dir, DATA_DIR / "SSDD_chars.feather", analyze="SSDD")
    hrsid_base = load_dataset_bundle(hrsid_cirt_dir, DATA_DIR / "HRSID_chars.feather", analyze="HRSID")

    # Fig 1
    plot_learning_dynamics_dual(ssdd_base, hrsid_base, fig_dir)

    # Fig 2
    plot_wright_map_and_information_dual(ssdd_base, hrsid_base, fig_dir)

    # Fig 3
    plot_item_archetypes_dual(ssdd_base, hrsid_base, fig_dir)

    # Fig 4
    plot_consensus_eirt_dual(ssdd_base, hrsid_base, fig_dir)

    # Fig 5
    plot_arch_dif_dual(ssdd_base, hrsid_base, fig_dir)

    # Fig 6
    plot_size_resolved_model_dif_compact(ssdd_base, hrsid_base, fig_dir)

    # Fig 7
    plot_closed_loop_and_ood_combined(ssdd_cl, hrsid_cl, fig_dir)

    # Supplementary Figs S1-S4 generated by explanatory_irt.py, see EIRT directories
    # Supplementary Figs S5 & S6
    plot_contrasting_characteristics_iccs(ds=ssdd_base, fig_dir=fig_dir, suffix='SSDD', fignum='figS5')
    plot_contrasting_characteristics_iccs(ds=hrsid_base, fig_dir=fig_dir, suffix='HRSID', fignum='figS6')

    # Supplementary Fig S7
    plot_closed_loop_regime_shifts_combined(ssdd=ssdd_cl, hrsid=hrsid_cl, fig_dir=fig_dir)

    # Supplementary Fig S8
    plot_closed_loop_additional_trajectories(ssdd_base, hrsid_base, ssdd_cl, hrsid_cl, fig_dir)


if __name__ == "__main__":
    main()
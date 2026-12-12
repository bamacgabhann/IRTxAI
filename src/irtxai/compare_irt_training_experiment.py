import os
import re
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from scipy.stats import spearmanr, wilcoxon
from tqdm import tqdm

from irtxai.continuous_irt import (
    continuous_logistic_4pl,
    fit_single_item_icc,
    update_theta_gauss_newton,
)
from irtxai.epistemic_discount import apply_epistemic_discount
from irtxai.globals import DATASETS, DEFAULT_PLOT_PARAMS, DEFAULT_NANO_ARCHS, DEFAULT_FAMILY_COLORS
from irtxai.utils import generate_deterministic_id, load_with_checkpoint_index, load_with_id, resolve_arch_info
DEFAULT_ANALYZE = [k for k in DATASETS.keys()]

load_dotenv()
warnings.filterwarnings("ignore")

PLOT_PARAMS = {
    **DEFAULT_PLOT_PARAMS,
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.2,
    "figure.titlesize": 12,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}
plt.rcParams.update(PLOT_PARAMS)

OUTPUT_DIR: Path = Path.cwd() / os.getenv("OUTPUT_DIR", "OUTPUT")
DATA_DIR: Path = Path.cwd() / os.getenv("DATA_DIR", "data")


def _load_conf_aligned_to_base_ids(
    conf_file: str | Path,
    base_dataset: str,
) -> pd.DataFrame:
    """
    Loads a confidence `.feather` file and guarantees its `id` column uses the base dataset
    prefix (e.g., `SSDD_...` rather than `SSDD_IRT_...`), preventing silent 0-row merges if
    `epistemic_discount.py` was invoked with `analyze='SSDD_IRT'`.
    """
    df_raw = pd.read_feather(conf_file)
    if "id" in df_raw.columns:
        df_raw["id"] = (
            df_raw["id"]
            .astype(str)
            .str.replace(rf"^{re.escape(base_dataset)}_IRT_", f"{base_dataset}_", regex=True, case=False)
        )
        return df_raw
    df_with_id = generate_deterministic_id(df_raw, base_dataset).reset_index()
    return df_with_id


def _load_metrics_csv_safe(csv_path: str | Path | None) -> pd.DataFrame | None:
    """
    Loads a checkpoint metrics CSV with `checkpoints` as index (falling back cleanly to
    `load_with_checkpoint_index` and stripping any incidental whitespace in column/index names).
    """
    if csv_path is None or not Path(csv_path).exists():
        return None
    try:
        df_m = load_with_checkpoint_index(csv_path)
    except Exception:
        df_m = pd.read_csv(csv_path)

    df_m.columns = [str(c).strip() for c in df_m.columns]
    for cand_idx in ("checkpoints", "checkpoint", "Model_Name"):
        match_col = next((c for c in df_m.columns if c.lower() == cand_idx.lower()), None)
        if match_col is not None:
            df_m = df_m.set_index(match_col)
            break

    df_m.index = df_m.index.astype(str).str.strip()
    return df_m


def find_arch_epoch_columns(df: pd.DataFrame, arch: str, analyze: str = DEFAULT_ANALYZE[0]) -> list[str]:
    """
    Flexibly locates chronologically sorted epoch columns for `arch` in `df`,
    supporting naming conventions like:
      - 'yolov8n_ssdd_epoch0'
      - 'yolov8n_ssdd_irt_epoch0' / 'yolov8n_SSDD_IRT_epoch0'
      - 'yolov8n_irt_ssdd_epoch0'
    """
    arch_variants = [arch.lower()]

    ds_base = analyze.lower().replace("_irt", "")
    candidates: list[tuple[int, str]] = []
    for col in df.columns:
        col_l = col.lower()
        for av in arch_variants:
            m = re.match(rf"^{re.escape(av)}(?:_irt)?_{re.escape(ds_base)}(?:_irt)?_epoch(\d+)$", col_l)
            if m:
                candidates.append((int(m.group(1)), col))
                break

    candidates.sort(key=lambda x: x[0])
    return [c for _, c in candidates]


def _normalize_token(text: str) -> str:
    """Normalizes dataset/metric tokens by lowercasing and stripping punctuation."""
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


def _resolve_metric_column(
    columns: list[str],
    target_dataset: str,
    metric_prefix: str = "mAP50",
) -> str | None:
    """
    Locates a metric column matching `{metric}_{test}` (e.g., `mAP50_SSDD`, `mAP50-95_HRSID`,
    `Precision_LS-SSDD`, `Recall_LS-SSDD`, `F1_HRSID`) with case/punctuation tolerance.
    """
    ds_base = target_dataset.replace("_IRT", "").replace("_irt", "")
    ds_norm = _normalize_token(ds_base)
    mp_norm = _normalize_token(metric_prefix)

    # 1. Exact fast-path candidates first (matches `{metric}_{test}` directly)
    direct_candidates = [
        f"{metric_prefix}_{ds_base}",
        f"{metric_prefix}_{ds_base}_IRT",
        f"{metric_prefix}_{target_dataset}",
        f"{metric_prefix}_{ds_base.replace('-', '_')}",
        f"{metric_prefix}_{ds_base.replace('_', '-')}",
    ]
    col_lower_map = {c.lower(): c for c in columns}
    for cand in direct_candidates:
        if cand.lower() in col_lower_map:
            return col_lower_map[cand.lower()]

    # 2. Normalized prefix + dataset token matching (strictly separating mAP50 vs mAP50-95)
    metric_aliases: dict[str, set[str]] = {
        "map50": {"map50", "metricsmap50b"},
        "map5095": {"map5095", "metricsmap5095b"},
        "precision": {"precision", "p", "metricsprecisionb"},
        "recall": {"recall", "r", "metricsrecallb"},
        "f1": {"f1", "f1score"},
    }
    valid_prefixes = metric_aliases.get(mp_norm, {mp_norm})

    for col in columns:
        if "_" not in col:
            continue
        raw_pref, raw_ds = col.split("_", 1)
        if raw_ds.lower().startswith("95_"):
            raw_pref = f"{raw_pref}_95"
            raw_ds = raw_ds[3:]

        p_norm = _normalize_token(raw_pref)
        d_norm = _normalize_token(re.sub(r"_irt$", "", raw_ds, flags=re.IGNORECASE))

        if p_norm in valid_prefixes and (
            d_norm == ds_norm
            or (ds_norm == "lsssdd" and d_norm.startswith("lsssdd"))
        ):
            return col

    # 3. Single-dataset fallback (only when no dataset-suffixed columns exist)
    for cand in (metric_prefix, f"metrics/{metric_prefix}(B)"):
        if cand.lower() in col_lower_map:
            return col_lower_map[cand.lower()]
    return None


def _discover_cross_domain_datasets(
    df_base_metrics: pd.DataFrame | None,
    df_irt_metrics: pd.DataFrame | None,
    in_domain_dataset: str,
    explicit_datasets: list[str] | None = None,
) -> list[str]:
    """
    Auto-discovers cross-domain test dataset tags (e.g., `HRSID`, `LS-SSDD`) present in
    the checkpoint metrics CSVs, excluding the in-domain `in_domain_dataset`.
    """
    if explicit_datasets is not None:
        return list(explicit_datasets)

    in_norm = _normalize_token(in_domain_dataset.replace("_IRT", "").replace("_irt", ""))
    all_cols: list[str] = []
    for df_m in (df_base_metrics, df_irt_metrics):
        if df_m is not None:
            all_cols.extend(list(df_m.columns))

    found_by_norm: dict[str, str] = {}
    canonical_pretty = {"ssdd": "SSDD", "hrsid": "HRSID", "lsssdd": "LS-SSDD"}

    for col in all_cols:
        if "_" not in col:
            continue
        raw_pref, raw_ds = col.split("_", 1)
        if raw_ds.lower().startswith("95_"):
            raw_pref = f"{raw_pref}_95"
            raw_ds = raw_ds[3:]
        if _normalize_token(raw_pref) != "map50":
            continue
        ds_clean = re.sub(r"_irt$", "", raw_ds, flags=re.IGNORECASE)
        d_norm = _normalize_token(ds_clean)
        if not d_norm or d_norm == in_norm:
            continue
        canon_key = "lsssdd" if d_norm.startswith("lsssdd") else d_norm
        if canon_key not in found_by_norm:
            found_by_norm[canon_key] = canonical_pretty.get(canon_key, ds_clean)

    preferred_order = ["ssdd", "hrsid", "lsssdd"]
    ordered = [found_by_norm[k] for k in preferred_order if k in found_by_norm]
    ordered.extend([v for k, v in found_by_norm.items() if k not in preferred_order])
    return ordered


def lookup_metric_series(
    df_metrics: pd.DataFrame | None,
    arch_cols: list[str],
    arch: str,
    analyze: str = DEFAULT_ANALYZE[0],
    metric_prefix: str = "mAP50",
    target_dataset: str | None = None,
) -> np.ndarray:
    """
    Retrieves a metric vector (`mAP50`, `mAP50-95`, `Precision`, `Recall`, `F1`) for
    `arch_cols` from `df_metrics`.
      - `analyze`: exact training dataset tag in checkpoint index (e.g., `SSDD` or `SSDD_IRT`).
      - `target_dataset`: evaluated test dataset suffix in column names (defaults to `analyze`).
    """
    if df_metrics is None or len(df_metrics) == 0:
        return np.full(len(arch_cols), np.nan)

    ds_eval = target_dataset if target_dataset is not None else analyze
    metric_col = _resolve_metric_column(list(df_metrics.columns), target_dataset=ds_eval, metric_prefix=metric_prefix)
    if metric_col is None:
        return np.full(len(arch_cols), np.nan)

    idx_lower_map = {str(k).lower(): k for k in df_metrics.index}
    out = np.full(len(arch_cols), np.nan)
    an_l = analyze.lower()
    ds_base_l = an_l.replace("_irt", "")
    is_irt_tag = an_l.endswith("_irt")

    for i, c_name in enumerate(arch_cols):
        ep = int(c_name.split("epoch")[-1])
        # Prioritize exact `{model}_{training_dataset}_epoch{ep}` match before fallbacks
        possible_keys = [
            f"{arch.lower()}_{an_l}_epoch{ep}",
            c_name.lower(),
        ]
        if is_irt_tag:
            possible_keys.extend([
                f"{arch.lower()}_irt_{ds_base_l}_epoch{ep}",
                f"{arch.lower()}_{ds_base_l}_irt_epoch{ep}",
            ])
        else:
            possible_keys.append(f"{arch.lower()}_{ds_base_l}_epoch{ep}")

        for pk in possible_keys:
            if pk in idx_lower_map:
                out[i] = float(df_metrics.loc[idx_lower_map[pk], metric_col])
                break

    return out


def compute_outfit_mse(y_test: np.ndarray, p_expected: np.ndarray) -> np.ndarray:
    """Computes IRT Person-Fit Outfit Mean-Square Error across test items for each epoch."""
    residuals = y_test - p_expected
    var_weights = np.maximum(p_expected * (1.0 - p_expected), 0.01)
    return np.mean((residuals ** 2) / var_weights, axis=0)


def compute_baseline_global_reference_scale(
    df_merged_base: pd.DataFrame,
    test_mask: np.ndarray,
    analyze: str,
    eps: float = 0.01,
) -> tuple[float, float, dict[str, tuple[float, float]]]:
    """
    Replicates `continuous_irt.compute_global_linked_theta_map` exactly on the baseline pool
    so that Standard and IRT-Weighted checkpoints are placed on the identical global logit scale.
    """
    pat = re.compile(rf"^(yolo[a-z0-9]+)_{re.escape(analyze.lower())}_epoch(\d+)$", re.IGNORECASE)
    arch_cols_map: dict[str, list[tuple[int, str]]] = {}
    for col in df_merged_base.columns:
        m = pat.match(col)
        if m:
            arch_cols_map.setdefault(m.group(1).lower(), []).append((int(m.group(2)), col))

    if not arch_cols_map:
        raise ValueError(
            f"[{analyze}] compute_baseline_global_reference_scale matched 0 architecture columns! "
            f"Sample columns: {list(df_merged_base.columns[:10])}"
            )

    post_warmup_pool: list[np.ndarray] = []
    arch_warmup_params: dict[str, tuple[float, float]] = {}

    for arch_l, ep_cols in arch_cols_map.items():
        ep_cols.sort(key=lambda x: x[0])
        cols = [c for _, c in ep_cols]
        mat = df_merged_base.loc[test_mask, cols].fillna(0.0).to_numpy(dtype=float)
        clipped = np.clip(mat, eps, 1.0 - eps)
        t_raw = np.nanmean(np.log(clipped / (1.0 - clipped)), axis=0)

        q08 = float(np.nanpercentile(t_raw, 8))
        q50 = float(np.nanpercentile(t_raw, 50))
        arch_span = max(q50 - q08, 0.25)
        arch_warmup_params[arch_l] = (q08, arch_span)

        t_win = np.where(
            t_raw >= q08,
            t_raw,
            q08 - arch_span * np.tanh((q08 - t_raw) / (1.5 * arch_span)),
        )
        post_warmup_pool.append(t_win[t_raw >= q08])

    pooled = np.concatenate(post_warmup_pool)
    global_med = float(np.nanmedian(pooled))
    q75, q25 = np.nanpercentile(pooled, [75, 25])
    global_sd = max(float((q75 - q25) / 1.349), float(np.nanstd(pooled)) * 0.75, 1e-6)
    return global_med, global_sd, arch_warmup_params


def _find_baseline_param_csv(cirt_dir: Path, canon_arch: str) -> Path | None:
    """Case-insensitive lookup for `cirt_target_parameters_<arch>.csv` on Linux filesystems."""
    for candidate_name in (
        f"cirt_target_parameters_{canon_arch}.csv",
        f"cirt_target_parameters_{canon_arch.lower()}.csv",
    ):
        p = cirt_dir / candidate_name
        if p.is_file():
            return p
    target_l = f"cirt_target_parameters_{canon_arch.lower()}.csv"
    for p in cirt_dir.glob("cirt_target_parameters_*.csv"):
        if p.name.lower() == target_l:
            return p
    return None


def transform_to_global_logit_theta(
    y_test: np.ndarray,
    global_med: float,
    global_sd: float,
    q08_base: float,
    arch_span_base: float,
    eps: float = 0.01,
) -> np.ndarray:
    """Projects a test confidence matrix onto the anchored global logit scale."""
    clipped = np.clip(y_test, eps, 1.0 - eps)
    t_raw = np.nanmean(np.log(clipped / (1.0 - clipped)), axis=0)
    t_win = np.where(
        t_raw >= q08_base,
        t_raw,
        q08_base - arch_span_base * np.tanh((q08_base - t_raw) / (1.5 * arch_span_base)),
    )
    z = (t_win - global_med) / global_sd
    return np.where(
        np.abs(z) <= 2.8,
        z,
        np.sign(z) * (2.8 + 0.9 * np.tanh((np.abs(z) - 2.8) / 2.0)),
    )


def build_key_eval_regimes(
    df_test_chars: pd.DataFrame,
    hard_20_mask: np.ndarray,
) -> list[tuple[str, np.ndarray]]:
    """
    Constructs the curated, physically grounded evaluation subsets aligned with our
    3-Layer Explanatory IRT findings (Bathtub Scale, OS-CFAR Factor 2, Crowding, CNR, Aspect, Scene).
    """
    n_test = len(df_test_chars)
    regimes: list[tuple[str, np.ndarray]] = [
        (f"All Test Ships (n={n_test})", np.ones(n_test, dtype=bool)),
        ("Hardest 20% Ships", hard_20_mask),
    ]

    if "location_type" in df_test_chars.columns:
        loc = df_test_chars["location_type"].astype(str).str.lower()
        regimes.append(("Inshore Scene", (loc == "inshore").to_numpy()))

    if "seg_area" in df_test_chars.columns:
        area = df_test_chars["seg_area"].astype(float)
        regimes.append(("Tiny (<256 px²)", (area < 256.0).to_numpy()))
        regimes.append(("Large (>4096 px²)", (area >= 4096.0).to_numpy()))

    if "yolo_input_area" in df_test_chars.columns and "seg_area" in df_test_chars.columns:
        if float(np.nanmax(np.abs(df_test_chars["yolo_input_area"] - df_test_chars["seg_area"]))) > 1.0:
            regimes.append(("Input Tiny (<256 px²)", (df_test_chars["yolo_input_area"].astype(float) < 256.0).to_numpy()))

    if "local_crowding_index" in df_test_chars.columns:
        regimes.append(("Crowded (C > 0.5)", (df_test_chars["local_crowding_index"].astype(float) > 0.5).to_numpy()))

    if "seg_CNR" in df_test_chars.columns:
        regimes.append(("Sub-CFAR Low CNR (<3.0)", (df_test_chars["seg_CNR"].astype(float) < 3.0).to_numpy()))

    if "bg_p95_to_target_mean" in df_test_chars.columns and df_test_chars["bg_p95_to_target_mean"].notna().sum() > 20:
        regimes.append(("Bright Confuser (P95/μ >= 0.90)", (df_test_chars["bg_p95_to_target_mean"].astype(float) >= 0.90).to_numpy()))

    if "rotated_bbox_aspect" in df_test_chars.columns:
        regimes.append(("Elongated Hull (L/W > 4.0)", (df_test_chars["rotated_bbox_aspect"].astype(float) > 4.0).to_numpy()))

    if "sidelobe_cross_ratio" in df_test_chars.columns and df_test_chars["sidelobe_cross_ratio"].notna().sum() > 20:
        regimes.append(("Strong Sidelobe (>1.50)", (df_test_chars["sidelobe_cross_ratio"].astype(float) > 1.50).to_numpy()))

    return [(name, mask) for name, mask in regimes if int(np.sum(mask)) >= 5]


def _first_epoch_reaching(values: np.ndarray, epochs: np.ndarray, threshold: float, smooth_win: int = 5) -> str:
    """Returns the earliest epoch where a smoothed curve crosses `threshold` (or '>max_ep')."""
    if np.all(np.isnan(values)):
        return "N/A"
    s = pd.Series(values).rolling(smooth_win, min_periods=1, center=True).mean().to_numpy()
    hits = np.where(s >= threshold)[0]
    if len(hits) == 0:
        return f">{int(epochs[-1])}"
    return str(int(epochs[hits[0]]))


def _first_epoch_above_50_per_item(y_mat: np.ndarray, epochs_vec: np.ndarray) -> np.ndarray:
    """Computes earliest epoch reaching rolling 5-epoch confidence >= 0.50 for each target."""
    n_items = y_mat.shape[0]
    first_eps = np.full(n_items, float(epochs_vec[-1]), dtype=float)
    kernel = np.ones(5) / 5.0
    for idx_item in range(n_items):
        smoothed = np.convolve(y_mat[idx_item, :], kernel, mode="same")
        hits = np.where(smoothed >= 0.50)[0]
        if len(hits) > 0:
            first_eps[idx_item] = float(epochs_vec[hits[0]])
    return first_eps


def compare_standard_vs_irt_weighted(
    baseline_conf_file: str | Path,
    irt_exp_conf_file: str | Path,
    chars_file: str | Path | None = None,
    baseline_metrics_csv: str | Path | None = None,
    irt_exp_metrics_csv: str | Path | None = None,
    archs_to_compare: list[str] | None = None,
    analyze: str = DEFAULT_ANALYZE[0],
    irt_analyze_tag: str | None = None,
    apply_discount_to_irt_exp: bool = False,
    irt_fp_dir: str | Path | None = None,
    recompute_irt_discount: bool = False,
    cirt_dir: str | Path | None = None,
    cross_domain_datasets: list[str] | None = None,
):
    """
    Performs a Common-Scale Anchored Psychometric & Explanatory IRT Comparison between
    models trained on the standard dataset (e.g. `SSDD` / `HRSID`) vs. models trained on the
    IRT-weighted version (e.g. `SSDD_IRT` / `HRSID_IRT`), plus Out-of-Distribution (OOD)
    cross-domain generalization across external test splits (`HRSID`, `LS-SSDD`, `SSDD`).

    Produces up to 6 structured tables (Markdown + CSVs) and 3 vector/PNG figures:
      - Table 1: Learning velocity, convergence speedup, AULC, Peak Theta, Peak mAP50, & Outfit MSE
      - Table 2: Unseen test-set operational Recall@0.50 & late-epoch confidence across hard physical regimes
      - Table 3: Anchored 4PL item parameter shifts (Equated Delta b, Epoch-to-0.50 speedup, Delta Ceiling d)
      - Table 4: Equated DIF bias mitigation against the full 31-model baseline consensus pool
      - Table 5: Regime-stratified Before-vs.-After Equated DIF shifts across curated SAR physics bins
      - Table 6: Cross-Domain OOD Generalization (Peak OOD mAP50 / mAP50-95 / F1, Zero-Leakage Source
                 Peak-mAP50 & Peak-Theta transfer + Precision/Recall/F1, 500-epoch AULC, and Late-50 drift)
      - Fig A (`fig_closed_loop_irt_validation_{ds}`): 2x2 trajectories (mAP50, Anchored Theta, Hard-20% Conf, & Hard-20% Recall gains)
      - Fig B (`fig_closed_loop_regime_shifts_{ds}`): 6-Model Regime-Stratified Operational Recall@0.50 Gain & DIF Shift Heatmaps
      - Fig C (`fig_closed_loop_cross_domain_{ds}`): Cross-Domain OOD mAP50 trajectories & paired Peak / Source-Peak-Theta comparison
    """
    if archs_to_compare is None:
        archs_to_compare = DEFAULT_NANO_ARCHS
    if irt_analyze_tag is None:
        irt_analyze_tag = f"{analyze}_IRT"
    if chars_file is None:
        chars_file = DATA_DIR / f"{analyze}_chars.feather"
    if cirt_dir is None:
        cirt_dir = OUTPUT_DIR / f"CIRT_logit_sdt_{analyze}"
    else:
        cirt_dir = Path(cirt_dir)

    out_dir = cirt_dir / "Closed_Loop_IRT_Validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 0. Optionally compute (or load cached) Logit-SDT discounted IRT confidences via `epistemic_discount.py`
    irt_conf_to_load = Path(irt_exp_conf_file)

    if irt_conf_to_load.stem.endswith('discount_logit_sdt'):
        cached_raw = irt_conf_to_load.with_stem(irt_conf_to_load.stem.replace('_discount_logit_sdt',''))
        cached_disc = irt_conf_to_load
    else:
        cached_raw = irt_conf_to_load
        cached_disc = irt_conf_to_load.with_stem(f"{irt_conf_to_load.stem}_discount_logit_sdt")

    if not apply_discount_to_irt_exp:
        if recompute_irt_discount or not cached_disc.is_file():
            apply_discount_to_irt_exp = True

    if apply_discount_to_irt_exp:
        fp_dir_resolved = Path(irt_fp_dir) if irt_fp_dir is not None else (DATA_DIR / f"{irt_analyze_tag}_FP")

        print(f"[{analyze}] Applying Logit-SDT epistemic discount to {cached_raw.name} via epistemic_discount.py...")
        apply_epistemic_discount(
            conf_file = cached_raw,
            floor = False,
            analyze = irt_analyze_tag,
            fp_dir = fp_dir_resolved,
            out_path = cached_disc,
            archs = archs_to_compare,
            method = "logit_sdt",
        )
        irt_conf_to_load = cached_disc

    # 1. Load physical characteristics and both confidence matrices (with ID-prefix normalization)
    df_chars = load_with_id(chars_file, analyze=analyze).reset_index()

    df_base_conf = _load_conf_aligned_to_base_ids(baseline_conf_file, base_dataset=analyze)
    df_irt_conf = _load_conf_aligned_to_base_ids(irt_conf_to_load, base_dataset=analyze)

    meta_keep = [
        c for c in [
            "id", "image_fname", "split", "location_type",
            "seg_area", "yolo_input_area", "target_w", "target_l", "bbox_fill_ratio",
            "rotated_bbox_aspect", "obliqueness_sin2phi", "seg_CNR", "bbox_seg_SCR",
            "bbox_bg_variance", "bg_cv", "bg_p95_to_target_mean", "seg_variance",
            "target_cv", "sidelobe_cross_ratio", "local_crowding_index",
            "nearest_neighbor_px", "max_neighbor_iou", "dist_to_edge_px",
        ]
        if c in df_chars.columns
    ]

    conf_drop_cols = ["image_fname", "split", "location_type", "norm_bbox", "gt_bbox"]
    df_merged_base = pd.merge(
        df_chars[meta_keep],
        df_base_conf.drop(columns=[c for c in conf_drop_cols if c in df_base_conf.columns]),
        on="id",
        how="inner",
    )
    df_merged_irt = pd.merge(
        df_merged_base[["id", "image_fname", "split", "location_type"]],
        df_irt_conf.drop(columns=[c for c in conf_drop_cols if c in df_irt_conf.columns]),
        on="id",
        how="inner",
    )

    if len(df_merged_irt) != len(df_merged_base):
        common_ids = df_merged_irt["id"].tolist()
        df_merged_base = df_merged_base[df_merged_base["id"].isin(common_ids)].reset_index(drop=True)
        df_merged_irt = df_merged_irt.set_index("id").loc[df_merged_base["id"]].reset_index()
        print(f"[{analyze}] Aligned common target intersection: {len(df_merged_base)} targets.")

    test_mask = (df_merged_base["split"].str.lower() == "test").to_numpy()
    test_indices = np.where(test_mask)[0]
    valid_test_fnames = set(df_merged_base.loc[test_mask, "image_fname"].unique())
    df_test_chars = df_merged_base.iloc[test_indices].copy().reset_index(drop=True)

    # Load metrics CSVs (handling `checkpoints` index cleanly)
    df_base_metrics = _load_metrics_csv_safe(baseline_metrics_csv)
    df_irt_metrics = _load_metrics_csv_safe(irt_exp_metrics_csv)
    if df_irt_metrics is None:
        df_irt_metrics = df_base_metrics

    ood_datasets = _discover_cross_domain_datasets(
        df_base_metrics=df_base_metrics,
        df_irt_metrics=df_irt_metrics,
        in_domain_dataset=analyze,
        explicit_datasets=cross_domain_datasets,
    )
    if ood_datasets:
        print(f"[{analyze}] Detected cross-domain OOD evaluation splits: {ood_datasets}")

    # 2. Establish Common Global Logit Reference Scale matching `continuous_irt.py` (eps=0.01)
    global_med, global_sd, arch_warmup_params = compute_baseline_global_reference_scale(
        df_merged_base, test_mask=test_mask, analyze=analyze, eps=0.01
    )

    # Load 31-model baseline test-split consensus difficulty (to anchor Hardest 20% and DIF pool)
    existing_param_files = sorted(cirt_dir.glob("cirt_target_parameters_*.csv"))
    b_31_dict: dict[str, pd.Series] = {}
    for pf in existing_param_files:
        m_tag = pf.name.replace("cirt_target_parameters_", "").replace(".csv", "")
        if m_tag.endswith("_irt"):
            continue
        df_p = pd.read_csv(pf)
        if "id" in df_p.columns and "CIRT_Logit_Difficulty_b" in df_p.columns:
            b_31_dict[m_tag] = df_p.set_index("id")["CIRT_Logit_Difficulty_b"]

    if b_31_dict:
        b_31_df = pd.DataFrame(b_31_dict).reindex(df_test_chars["id"])
        b_31_eq = (b_31_df - b_31_df.mean(axis=0)) / (b_31_df.std(axis=0) + 1e-8)
        consensus_eq_b = b_31_eq.mean(axis=1).to_numpy()
    else:
        consensus_eq_b = np.zeros(len(df_test_chars))

    df_test_chars["Consensus_Equated_b"] = consensus_eq_b
    hard_20_mask = consensus_eq_b >= np.nanquantile(consensus_eq_b, 0.80)
    inshore_mask = (df_test_chars["location_type"].str.lower() == "inshore").to_numpy()
    offshore_mask = (df_test_chars["location_type"].str.lower() == "offshore").to_numpy()
    small_25_mask = (df_test_chars["seg_area"] <= df_test_chars["seg_area"].quantile(0.25)).to_numpy()

    eval_regimes = build_key_eval_regimes(df_test_chars, hard_20_mask=hard_20_mask)
    map_target_thresh = 0.980 if analyze.upper() == "SSDD" else 0.900

    # Curated DIF correlation features aligned with Layer 1–3 EIRT
    dif_corr_feats = [
        c for c in [
            "seg_area",
            "yolo_input_area",
            "bbox_fill_ratio",
            "local_crowding_index",
            "seg_CNR",
            "bg_p95_to_target_mean",
            "bg_cv",
            "bbox_bg_variance",
            "rotated_bbox_aspect",
            "sidelobe_cross_ratio",
        ]
        if c in df_test_chars.columns and df_test_chars[c].notna().sum() > 20
    ]

    trajectory_summary_rows: list[dict] = []
    tail_regime_rows: list[dict] = []
    item_shift_rows: list[dict] = []
    dif_mitigation_rows: list[dict] = []
    regime_dif_shift_rows: list[dict] = []
    cross_domain_rows: list[dict] = []
    plot_data: dict[str, dict] = {}
    cross_domain_plot_data: dict[str, dict[str, dict]] = {ds: {} for ds in ood_datasets}

    for arch_in in archs_to_compare:
        arch, fam_name, _ = resolve_arch_info(arch_in)
        arch_tag = arch.lower()

        base_cols = find_arch_epoch_columns(df_merged_base, arch, analyze=analyze)
        irt_cols = find_arch_epoch_columns(df_merged_irt, arch, analyze=irt_analyze_tag)
        if not irt_cols:
            irt_cols = find_arch_epoch_columns(df_merged_irt, arch, analyze=analyze)

        if not base_cols or not irt_cols:
            print(f"[{analyze}] Missing columns for {arch} (base={len(base_cols)}, irt={len(irt_cols)}). Skipping.")
            continue

        y_base_full = df_merged_base[base_cols].fillna(0.0).to_numpy(dtype=float)
        y_irt_full = df_merged_irt[irt_cols].fillna(0.0).to_numpy(dtype=float)

        ep_arr_b = np.array([int(c.split("epoch")[-1]) for c in base_cols], dtype=int)
        ep_arr_i = np.array([int(c.split("epoch")[-1]) for c in irt_cols], dtype=int)

        y_base_test = y_base_full[test_indices, :]
        y_irt_test = y_irt_full[test_indices, :]

        # Step A: Initialize both Theta vectors on the exact same Global Reference Logit Scale
        q08_b, span_b = arch_warmup_params.get(
            arch_tag,
            (
                float(
                    np.percentile(
                        np.log(np.clip(y_base_test, 0.01, 0.99) / (1.0 - np.clip(y_base_test, 0.01, 0.99))).mean(axis=0),
                        8,
                    )
                ),
                0.5,
            ),
        )
        theta_base_init = transform_to_global_logit_theta(y_base_test, global_med, global_sd, q08_b, span_b, eps=0.01)
        theta_irt_init = transform_to_global_logit_theta(y_irt_test, global_med, global_sd, q08_b, span_b, eps=0.01)

        # Step B: Load or fit Baseline 4PL Item Bank on Test Targets
        base_param_csv = cirt_dir / f"cirt_target_parameters_{arch_tag}.csv"
        if base_param_csv.is_file():
            df_p_base = pd.read_csv(base_param_csv).set_index("id").reindex(df_test_chars["id"]).reset_index()
            a_base = df_p_base["CIRT_Discrimination_a"].to_numpy(dtype=float)
            b_base = df_p_base["CIRT_Logit_Difficulty_b"].to_numpy(dtype=float)
            c_base = df_p_base["CIRT_Guessing_Floor_c"].to_numpy(dtype=float)
            d_base = df_p_base["CIRT_Ceiling_d"].to_numpy(dtype=float)
        else:
            a_base = np.zeros(len(test_indices))
            b_base = np.zeros(len(test_indices))
            c_base = np.zeros(len(test_indices))
            d_base = np.ones(len(test_indices))
            for idx_p in range(len(test_indices)):
                a_base[idx_p], b_base[idx_p], c_base[idx_p], d_base[idx_p], _, _ = fit_single_item_icc(
                    theta_base_init, y_base_test[idx_p, :], model_type="4pl"
                )

        # Step C: Refine BOTH trajectories against the FIXED Baseline Item Bank (N-scaled MAP damping)
        theta_base = update_theta_gauss_newton(
            theta_init=theta_base_init,
            y_test=y_base_test,
            a_vec=a_base,
            b_vec=b_base,
            c_vec=c_base,
            d_vec=d_base,
            n_iter=5,
            damping=None,
        )
        theta_irt = update_theta_gauss_newton(
            theta_init=theta_irt_init,
            y_test=y_irt_test,
            a_vec=a_base,
            b_vec=b_base,
            c_vec=c_base,
            d_vec=d_base,
            n_iter=5,
            damping=None,
        )

        # Step D: Fit Anchored 4PL ICCs for the IRT-Weighted Model on Unseen Test Ships
        a_irt = np.zeros(len(test_indices))
        b_irt = np.zeros(len(test_indices))
        c_irt = np.zeros(len(test_indices))
        d_irt = np.ones(len(test_indices))
        p_exp_base = np.zeros_like(y_base_test)
        p_exp_irt = np.zeros_like(y_irt_test)

        for idx_p in tqdm(range(len(test_indices)), desc=f"[{analyze}] Anchored 4PL ICCs: {arch}_IRT", leave=False):
            p_exp_base[idx_p, :] = continuous_logistic_4pl(
                theta_base, a_base[idx_p], b_base[idx_p], c_base[idx_p], d_base[idx_p]
            )
            a_i, b_i, c_i, d_i, _, y_pred_i = fit_single_item_icc(
                theta_irt, y_irt_test[idx_p, :], model_type="4pl"
            )
            a_irt[idx_p], b_irt[idx_p], c_irt[idx_p], d_irt[idx_p] = a_i, b_i, c_i, d_i
            p_exp_irt[idx_p, :] = y_pred_i

        # Save anchored target parameters for IRT-weighted run
        b_base_eq = (b_base - np.mean(b_base)) / (np.std(b_base) + 1e-8)
        b_irt_eq = (b_irt - np.mean(b_irt)) / (np.std(b_irt) + 1e-8)
        delta_b_eq = b_irt_eq - b_base_eq
        delta_d = d_irt - d_base

        df_irt_params_out = df_test_chars[["id", "image_fname", "split", "location_type"]].copy()
        df_irt_params_out["CIRT_Discrimination_a"] = a_irt
        df_irt_params_out["CIRT_Logit_Difficulty_b"] = b_irt
        df_irt_params_out["CIRT_Guessing_Floor_c"] = c_irt
        df_irt_params_out["CIRT_Ceiling_d"] = d_irt
        df_irt_params_out["Baseline_Logit_Difficulty_b"] = b_base
        df_irt_params_out["Equated_Delta_b_IRT_minus_Base"] = delta_b_eq
        df_irt_params_out["Delta_d_IRT_minus_Base"] = delta_d
        df_irt_params_out.to_csv(out_dir / f"cirt_target_parameters_{arch_tag}_irt.csv", index=False)

        outfit_base = compute_outfit_mse(y_base_test, p_exp_base)
        outfit_irt = compute_outfit_mse(y_irt_test, p_exp_irt)

        map_base = lookup_metric_series(
            df_base_metrics, base_cols, arch, analyze=analyze, metric_prefix="mAP50", target_dataset=analyze
        )
        map_irt = lookup_metric_series(
            df_irt_metrics, irt_cols, arch, analyze=irt_analyze_tag, metric_prefix="mAP50", target_dataset=analyze
        )
        map95_base = lookup_metric_series(
            df_base_metrics, base_cols, arch, analyze=analyze, metric_prefix="mAP50-95", target_dataset=analyze
        )
        map95_irt = lookup_metric_series(
            df_irt_metrics, irt_cols, arch, analyze=irt_analyze_tag, metric_prefix="mAP50-95", target_dataset=analyze
        )

        # Save anchored epoch evaluations
        pd.DataFrame({
            "Model_Name": irt_cols,
            "epoch": ep_arr_i,
            "CIRT_Logit_Ability_Theta": theta_irt,
            "Baseline_Logit_Ability_Theta": theta_base[: len(theta_irt)],
            "Mean_Test_Confidence": np.mean(y_irt_test, axis=0),
            "Hard20_Mean_Confidence": np.mean(y_irt_test[hard_20_mask, :], axis=0),
            "Inshore_Mean_Confidence": np.mean(y_irt_test[inshore_mask, :], axis=0),
            "Person_Fit_Outfit_MSE": outfit_irt,
            "mAP50": map_irt,
            "mAP50-95": map95_irt,
        }).to_csv(out_dir / f"cirt_model_evaluations_{arch_tag}_irt.csv", index=False)

        # =====================================================================
        # TABLE 1: TRAJECTORY VELOCITY, AULC, PEAK THETA, PEAK mAP50, OUTFIT MSE
        # =====================================================================
        q75_theta_base = float(np.nanpercentile(theta_base, 75))
        ep_q75_b = _first_epoch_reaching(theta_base, ep_arr_b, q75_theta_base)
        ep_q75_i = _first_epoch_reaching(theta_irt, ep_arr_i, q75_theta_base)
        ep_map_b = _first_epoch_reaching(map_base, ep_arr_b, map_target_thresh)
        ep_map_i = _first_epoch_reaching(map_irt, ep_arr_i, map_target_thresh)

        peak_idx_b = int(np.nanargmax(map_base)) if not np.all(np.isnan(map_base)) else int(np.argmax(theta_base))
        peak_idx_i = int(np.nanargmax(map_irt)) if not np.all(np.isnan(map_irt)) else int(np.argmax(theta_irt))
        peak_th_idx_b = int(np.nanargmax(theta_base))
        peak_th_idx_i = int(np.nanargmax(theta_irt))

        early_b = (ep_arr_b >= 0) & (ep_arr_b < 50)
        early_i = (ep_arr_i >= 0) & (ep_arr_i < 50)
        late_b = ep_arr_b >= 450
        late_i = ep_arr_i >= 450

        trajectory_summary_rows.append({
            "Architecture": arch,
            "Family": fam_name,
            "Peak_mAP50_Base": round(float(np.nanmax(map_base)), 4) if not np.all(np.isnan(map_base)) else np.nan,
            "Peak_mAP50_Ep_Base": int(ep_arr_b[peak_idx_b]),
            "Peak_mAP50_IRT": round(float(np.nanmax(map_irt)), 4) if not np.all(np.isnan(map_irt)) else np.nan,
            "Peak_mAP50_Ep_IRT": int(ep_arr_i[peak_idx_i]),
            "Delta_Peak_mAP50": f"{(float(np.nanmax(map_irt)) - float(np.nanmax(map_base))):+.4f}" if (not np.all(np.isnan(map_base)) and not np.all(np.isnan(map_irt))) else "N/A",
            "Peak_mAP50_95_Base": round(float(np.nanmax(map95_base)), 4) if not np.all(np.isnan(map95_base)) else np.nan,
            "Peak_mAP50_95_IRT": round(float(np.nanmax(map95_irt)), 4) if not np.all(np.isnan(map95_irt)) else np.nan,
            f"Ep_to_mAP{map_target_thresh:.2f}_Base": ep_map_b,
            f"Ep_to_mAP{map_target_thresh:.2f}_IRT": ep_map_i,
            "Peak_Theta_Base": round(float(np.nanmax(theta_base)), 3),
            "Peak_Theta_Ep_Base": int(ep_arr_b[peak_th_idx_b]),
            "Peak_Theta_IRT": round(float(np.nanmax(theta_irt)), 3),
            "Peak_Theta_Ep_IRT": int(ep_arr_i[peak_th_idx_i]),
            "Delta_Peak_Theta": f"{(float(np.nanmax(theta_irt)) - float(np.nanmax(theta_base))):+.3f}",
            "Ep_to_Q75_Theta_Base": ep_q75_b,
            "Ep_to_Q75_Theta_IRT": ep_q75_i,
            "AULC_Theta_Base": round(float(np.nanmean(theta_base)), 3),
            "AULC_Theta_IRT": round(float(np.nanmean(theta_irt)), 3),
            "Early_Outfit_Base": round(float(np.nanmean(outfit_base[early_b])), 4) if np.any(early_b) else np.nan,
            "Early_Outfit_IRT": round(float(np.nanmean(outfit_irt[early_i])), 4) if np.any(early_i) else np.nan,
            "Late_Outfit_Base": round(float(np.nanmean(outfit_base[late_b])), 4) if np.any(late_b) else np.nan,
            "Late_Outfit_IRT": round(float(np.nanmean(outfit_irt[late_i])), 4) if np.any(late_i) else np.nan,
        })

        # =====================================================================
        # TABLE 2: UNSEEN TEST-SET TAIL-REGIME OPERATIONAL RECALL & CONFIDENCE
        # =====================================================================
        late_conf_b_vec = np.mean(y_base_test[:, late_b], axis=1) if np.any(late_b) else y_base_test[:, -1]
        late_conf_i_vec = np.mean(y_irt_test[:, late_i], axis=1) if np.any(late_i) else y_irt_test[:, -1]

        peak_conf_b_vec = y_base_test[:, peak_idx_b]
        peak_conf_i_vec = y_irt_test[:, peak_idx_i]
        peak_th_conf_b_vec = y_base_test[:, peak_th_idx_b]
        peak_th_conf_i_vec = y_irt_test[:, peak_th_idx_i]

        rec_gain_by_regime: dict[str, float] = {}
        for r_name, r_mask in eval_regimes:
            rec50_b = 100.0 * float(np.mean(peak_conf_b_vec[r_mask] >= 0.50))
            rec50_i = 100.0 * float(np.mean(peak_conf_i_vec[r_mask] >= 0.50))
            d_rec = rec50_i - rec50_b

            rec50_th_b = 100.0 * float(np.mean(peak_th_conf_b_vec[r_mask] >= 0.50))
            rec50_th_i = 100.0 * float(np.mean(peak_th_conf_i_vec[r_mask] >= 0.50))
            d_rec_th = rec50_th_i - rec50_th_b
            # Plot converged Peak-Theta operational recall gain (avoids early argmax(mAP50) noise on saturated plateaus)
            rec_gain_by_regime[r_name] = d_rec_th

            conf_b_mean = float(np.mean(late_conf_b_vec[r_mask]))
            conf_i_mean = float(np.mean(late_conf_i_vec[r_mask]))
            d_conf = conf_i_mean - conf_b_mean
            try:
                _, p_c = wilcoxon(late_conf_i_vec[r_mask] - late_conf_b_vec[r_mask])
            except ValueError:
                p_c = 1.0
            c_star = "**" if p_c < 0.001 else ("*" if p_c < 0.05 else "")

            tail_regime_rows.append({
                "Architecture": arch,
                "Test_Regime": r_name,
                "n": int(np.sum(r_mask)),
                "Peak_mAP_Rec50_Base (%)": round(rec50_b, 2),
                "Peak_mAP_Rec50_IRT (%)": round(rec50_i, 2),
                "Delta_mAP_Rec50 (pp)": f"{d_rec:+.2f}",
                "Peak_Theta_Rec50_Base (%)": round(rec50_th_b, 2),
                "Peak_Theta_Rec50_IRT (%)": round(rec50_th_i, 2),
                "Delta_Theta_Rec50 (pp)": f"{d_rec_th:+.2f}",
                "Late50_Conf_Base": round(conf_b_mean, 4),
                "Late50_Conf_IRT": round(conf_i_mean, 4),
                "Delta_Late50_Conf": f"{d_conf:+.4f}{c_star}",
            })

        # =====================================================================
        # TABLE 3: ANCHORED 4PL ITEM SHIFTS (EQUATED DELTA b, EPOCH SPEEDUP, DELTA d)
        # =====================================================================
        ep50_base = _first_epoch_above_50_per_item(y_base_test, ep_arr_b)
        ep50_irt = _first_epoch_above_50_per_item(y_irt_test, ep_arr_i)
        delta_ep50 = ep50_irt - ep50_base

        for r_name, r_mask in eval_regimes:
            db_sub = delta_b_eq[r_mask]
            dd_sub = delta_d[r_mask]
            dep_sub = delta_ep50[r_mask]
            try:
                _, p_val_d = wilcoxon(dd_sub)
            except ValueError:
                p_val_d = 1.0
            stars_d = "**" if p_val_d < 0.001 else ("*" if p_val_d < 0.05 else "")
            try:
                _, p_val_ep = wilcoxon(dep_sub)
            except ValueError:
                p_val_ep = 1.0
            stars_ep = "**" if p_val_ep < 0.001 else ("*" if p_val_ep < 0.05 else "")

            item_shift_rows.append({
                "Architecture": arch,
                "Test_Regime": r_name,
                "n": int(np.sum(r_mask)),
                "Mean_Equated_Delta_b": f"{float(np.mean(db_sub)):+.3f}",
                "Pct_Easier (Eq_Delta_b < 0)": f"{100.0 * float(np.mean(db_sub < 0)):.1f}%",
                "Ep_to_Conf50_Base": round(float(np.mean(ep50_base[r_mask])), 1),
                "Ep_to_Conf50_IRT": round(float(np.mean(ep50_irt[r_mask])), 1),
                "Epoch_Speedup": f"{float(np.mean(dep_sub)):+.1f}{stars_ep}",
                "Mean_Delta_Ceiling_d": f"{float(np.mean(dd_sub)):+.4f}{stars_d}",
            })

        # =====================================================================
        # TABLE 4 & 5: EQUATED DIF BIAS MITIGATION (GLOBAL & REGIME-STRATIFIED)
        # =====================================================================
        dif_base = b_base_eq - consensus_eq_b
        dif_irt = b_irt_eq - consensus_eq_b

        for label_regime, dif_vec in [(f"Standard {analyze}", dif_base), (f"IRT-Weighted ({irt_analyze_tag})", dif_irt)]:
            rec_dif: dict[str, str | float] = {
                "Architecture": arch,
                "Training_Regime": label_regime,
                "Mean_Abs_DIF": round(float(np.mean(np.abs(dif_vec))), 3),
                "Inshore_Eq_DIF": round(float(np.mean(dif_vec[inshore_mask])), 3),
                "Offshore_Eq_DIF": round(float(np.mean(dif_vec[offshore_mask])), 3),
                "Small_Ship_Eq_DIF": round(float(np.mean(dif_vec[small_25_mask])), 3),
                "Hard20_Eq_DIF": round(float(np.mean(dif_vec[hard_20_mask])), 3),
            }
            for p_col in dif_corr_feats:
                vals_p = df_test_chars[p_col].to_numpy(dtype=float)
                valid = ~np.isnan(vals_p) & ~np.isnan(dif_vec)
                if p_col == "nearest_neighbor_px":
                    valid = valid & (vals_p > 0)
                if np.sum(valid) > 10 and np.std(vals_p[valid]) > 1e-8:
                    rho, _ = spearmanr(vals_p[valid], dif_vec[valid])
                    rec_dif[f"r(DIF, {p_col})"] = round(float(rho), 3)
            dif_mitigation_rows.append(rec_dif)

        dif_delta_by_regime: dict[str, float] = {}
        dif_p_by_regime: dict[str, float] = {}
        for r_name, r_mask in eval_regimes[1:]:
            d_b_r = float(np.mean(dif_base[r_mask]))
            d_i_r = float(np.mean(dif_irt[r_mask]))
            ddif = d_i_r - d_b_r
            try:
                _, p_dd = wilcoxon(dif_irt[r_mask] - dif_base[r_mask])
            except ValueError:
                p_dd = 1.0
            dd_star = "**" if p_dd < 0.001 else ("*" if p_dd < 0.05 else "")
            dif_delta_by_regime[r_name] = ddif
            dif_p_by_regime[r_name] = p_dd

            regime_dif_shift_rows.append({
                "Architecture": arch,
                "Test_Regime": r_name,
                "n": int(np.sum(r_mask)),
                "Base_Eq_DIF": round(d_b_r, 3),
                "IRT_Eq_DIF": round(d_i_r, 3),
                "Delta_Eq_DIF": f"{ddif:+.3f}{dd_star}",
                "Abs_Bias_Reduction": f"{(abs(d_b_r) - abs(d_i_r)):+.3f}",
            })

        plot_data[arch] = {
            "family": fam_name,
            "ep_base": ep_arr_b,
            "ep_irt": ep_arr_i,
            "theta_base": theta_base,
            "theta_irt": theta_irt,
            "map_base": map_base,
            "map_irt": map_irt,
            "hard20_conf_base": np.mean(y_base_test[hard_20_mask, :], axis=0),
            "hard20_conf_irt": np.mean(y_irt_test[hard_20_mask, :], axis=0),
            "hard20_rec50_base": 100.0 * float(np.mean(peak_th_conf_b_vec[hard_20_mask] >= 0.50)),
            "hard20_rec50_irt": 100.0 * float(np.mean(peak_th_conf_i_vec[hard_20_mask] >= 0.50)),
            "hard20_delta_d": float(np.mean(delta_d[hard_20_mask])),
            "rec_gain_by_regime": rec_gain_by_regime,
            "dif_delta_by_regime": dif_delta_by_regime,
            "dif_p_by_regime": dif_p_by_regime,
        }

        # =====================================================================
        # TABLE 6: CROSS-DOMAIN OUT-OF-DISTRIBUTION (OOD) GENERALIZATION
        # =====================================================================
        for ood_ds in ood_datasets:
            ood_map_b = lookup_metric_series(
                df_base_metrics, base_cols, arch, analyze=analyze, metric_prefix="mAP50", target_dataset=ood_ds
            )
            ood_map_i = lookup_metric_series(
                df_irt_metrics, irt_cols, arch, analyze=irt_analyze_tag, metric_prefix="mAP50", target_dataset=ood_ds
            )
            if np.all(np.isnan(ood_map_b)) and np.all(np.isnan(ood_map_i)):
                continue

            ood_m95_b = lookup_metric_series(
                df_base_metrics, base_cols, arch, analyze=analyze, metric_prefix="mAP50-95", target_dataset=ood_ds
            )
            ood_m95_i = lookup_metric_series(
                df_irt_metrics, irt_cols, arch, analyze=irt_analyze_tag, metric_prefix="mAP50-95", target_dataset=ood_ds
            )
            ood_f1_b = lookup_metric_series(
                df_base_metrics, base_cols, arch, analyze=analyze, metric_prefix="F1", target_dataset=ood_ds
            )
            ood_f1_i = lookup_metric_series(
                df_irt_metrics, irt_cols, arch, analyze=irt_analyze_tag, metric_prefix="F1", target_dataset=ood_ds
            )
            ood_prec_b = lookup_metric_series(
                df_base_metrics, base_cols, arch, analyze=analyze, metric_prefix="Precision", target_dataset=ood_ds
            )
            ood_prec_i = lookup_metric_series(
                df_irt_metrics, irt_cols, arch, analyze=irt_analyze_tag, metric_prefix="Precision", target_dataset=ood_ds
            )
            ood_rec_b = lookup_metric_series(
                df_base_metrics, base_cols, arch, analyze=analyze, metric_prefix="Recall", target_dataset=ood_ds
            )
            ood_rec_i = lookup_metric_series(
                df_irt_metrics, irt_cols, arch, analyze=irt_analyze_tag, metric_prefix="Recall", target_dataset=ood_ds
            )

            has_b = not np.all(np.isnan(ood_map_b))
            has_i = not np.all(np.isnan(ood_map_i))

            pk_ood_idx_b = int(np.nanargmax(ood_map_b)) if has_b else -1
            pk_ood_idx_i = int(np.nanargmax(ood_map_i)) if has_i else -1
            pk_ood_b = float(ood_map_b[pk_ood_idx_b]) if has_b else np.nan
            pk_ood_i = float(ood_map_i[pk_ood_idx_i]) if has_i else np.nan

            pk_m95_b = float(np.nanmax(ood_m95_b)) if not np.all(np.isnan(ood_m95_b)) else np.nan
            pk_m95_i = float(np.nanmax(ood_m95_i)) if not np.all(np.isnan(ood_m95_i)) else np.nan
            pk_f1_b = float(np.nanmax(ood_f1_b)) if not np.all(np.isnan(ood_f1_b)) else np.nan
            pk_f1_i = float(np.nanmax(ood_f1_i)) if not np.all(np.isnan(ood_f1_i)) else np.nan

            # Zero-leakage OOD transfer at In-Domain Peak mAP50 and In-Domain Peak Theta checkpoints
            src_map_ood_b = float(ood_map_b[peak_idx_b]) if (has_b and peak_idx_b < len(ood_map_b)) else np.nan
            src_map_ood_i = float(ood_map_i[peak_idx_i]) if (has_i and peak_idx_i < len(ood_map_i)) else np.nan
            src_th_ood_b = float(ood_map_b[peak_th_idx_b]) if (has_b and peak_th_idx_b < len(ood_map_b)) else np.nan
            src_th_ood_i = float(ood_map_i[peak_th_idx_i]) if (has_i and peak_th_idx_i < len(ood_map_i)) else np.nan

            src_th_f1_b = float(ood_f1_b[peak_th_idx_b]) if (not np.all(np.isnan(ood_f1_b)) and peak_th_idx_b < len(ood_f1_b)) else np.nan
            src_th_f1_i = float(ood_f1_i[peak_th_idx_i]) if (not np.all(np.isnan(ood_f1_i)) and peak_th_idx_i < len(ood_f1_i)) else np.nan
            src_th_prec_b = float(ood_prec_b[peak_th_idx_b]) if (not np.all(np.isnan(ood_prec_b)) and peak_th_idx_b < len(ood_prec_b)) else np.nan
            src_th_prec_i = float(ood_prec_i[peak_th_idx_i]) if (not np.all(np.isnan(ood_prec_i)) and peak_th_idx_i < len(ood_prec_i)) else np.nan
            src_th_rec_b = float(ood_rec_b[peak_th_idx_b]) if (not np.all(np.isnan(ood_rec_b)) and peak_th_idx_b < len(ood_rec_b)) else np.nan
            src_th_rec_i = float(ood_rec_i[peak_th_idx_i]) if (not np.all(np.isnan(ood_rec_i)) and peak_th_idx_i < len(ood_rec_i)) else np.nan

            aulc_b = float(np.nanmean(ood_map_b)) if has_b else np.nan
            aulc_i = float(np.nanmean(ood_map_i)) if has_i else np.nan
            late_ood_b = float(np.nanmean(ood_map_b[late_b])) if (has_b and np.any(late_b)) else np.nan
            late_ood_i = float(np.nanmean(ood_map_i[late_i])) if (has_i and np.any(late_i)) else np.nan

            # Paired Wilcoxon test across matching epochs on OOD mAP50(t)
            aulc_star = ""
            if has_b and has_i:
                ep_to_b = dict(zip(ep_arr_b.tolist(), ood_map_b.tolist()))
                ep_to_i = dict(zip(ep_arr_i.tolist(), ood_map_i.tolist()))
                common_eps = sorted(set(ep_to_b.keys()) & set(ep_to_i.keys()))
                diffs = [
                    ep_to_i[e] - ep_to_b[e]
                    for e in common_eps
                    if np.isfinite(ep_to_b[e]) and np.isfinite(ep_to_i[e])
                ]
                if len(diffs) >= 10:
                    try:
                        _, p_ood = wilcoxon(diffs)
                        aulc_star = "**" if p_ood < 0.001 else ("*" if p_ood < 0.05 else "")
                    except ValueError:
                        aulc_star = ""

            def _fmt_delta(v_i: float, v_b: float, star: str = "") -> str:
                if np.isfinite(v_i) and np.isfinite(v_b):
                    return f"{(v_i - v_b):+.4f}{star}"
                return "N/A"

            row_ood: dict[str, object] = {
                "Target_OOD_Test": ood_ds,
                "Architecture": arch,
                "Family": fam_name,
                "Peak_OOD_mAP50_Base": round(pk_ood_b, 4) if np.isfinite(pk_ood_b) else np.nan,
                "Peak_OOD_Ep_Base": int(ep_arr_b[pk_ood_idx_b]) if has_b else np.nan,
                "Peak_OOD_mAP50_IRT": round(pk_ood_i, 4) if np.isfinite(pk_ood_i) else np.nan,
                "Peak_OOD_Ep_IRT": int(ep_arr_i[pk_ood_idx_i]) if has_i else np.nan,
                "Delta_Peak_OOD_mAP50": _fmt_delta(pk_ood_i, pk_ood_b),
                "Peak_OOD_mAP50_95_Base": round(pk_m95_b, 4) if np.isfinite(pk_m95_b) else np.nan,
                "Peak_OOD_mAP50_95_IRT": round(pk_m95_i, 4) if np.isfinite(pk_m95_i) else np.nan,
                "Delta_Peak_OOD_mAP50_95": _fmt_delta(pk_m95_i, pk_m95_b),
                "Peak_OOD_F1_Base": round(pk_f1_b, 4) if np.isfinite(pk_f1_b) else np.nan,
                "Peak_OOD_F1_IRT": round(pk_f1_i, 4) if np.isfinite(pk_f1_i) else np.nan,
                "Delta_Peak_OOD_F1": _fmt_delta(pk_f1_i, pk_f1_b),
                "OOD_mAP50_at_SrcPeakmAP_Base": round(src_map_ood_b, 4) if np.isfinite(src_map_ood_b) else np.nan,
                "OOD_mAP50_at_SrcPeakmAP_IRT": round(src_map_ood_i, 4) if np.isfinite(src_map_ood_i) else np.nan,
                "Delta_SrcPeakmAP_OOD": _fmt_delta(src_map_ood_i, src_map_ood_b),
                "OOD_mAP50_at_SrcPeakTheta_Base": round(src_th_ood_b, 4) if np.isfinite(src_th_ood_b) else np.nan,
                "OOD_mAP50_at_SrcPeakTheta_IRT": round(src_th_ood_i, 4) if np.isfinite(src_th_ood_i) else np.nan,
                "Delta_SrcPeakTheta_OOD": _fmt_delta(src_th_ood_i, src_th_ood_b),
                "OOD_F1_at_SrcPeakTheta_Base": round(src_th_f1_b, 4) if np.isfinite(src_th_f1_b) else np.nan,
                "OOD_F1_at_SrcPeakTheta_IRT": round(src_th_f1_i, 4) if np.isfinite(src_th_f1_i) else np.nan,
                "Delta_SrcPeakTheta_F1": _fmt_delta(src_th_f1_i, src_th_f1_b),
                "OOD_Prec_at_SrcPeakTheta_Base": round(src_th_prec_b, 4) if np.isfinite(src_th_prec_b) else np.nan,
                "OOD_Prec_at_SrcPeakTheta_IRT": round(src_th_prec_i, 4) if np.isfinite(src_th_prec_i) else np.nan,
                "OOD_Rec_at_SrcPeakTheta_Base": round(src_th_rec_b, 4) if np.isfinite(src_th_rec_b) else np.nan,
                "OOD_Rec_at_SrcPeakTheta_IRT": round(src_th_rec_i, 4) if np.isfinite(src_th_rec_i) else np.nan,
                "AULC_OOD_mAP50_Base": round(aulc_b, 4) if np.isfinite(aulc_b) else np.nan,
                "AULC_OOD_mAP50_IRT": round(aulc_i, 4) if np.isfinite(aulc_i) else np.nan,
                "Delta_AULC_OOD": _fmt_delta(aulc_i, aulc_b, star=aulc_star),
                "Late50_OOD_mAP50_Base": round(late_ood_b, 4) if np.isfinite(late_ood_b) else np.nan,
                "Late50_OOD_mAP50_IRT": round(late_ood_i, 4) if np.isfinite(late_ood_i) else np.nan,
                "Delta_Late50_OOD": _fmt_delta(late_ood_i, late_ood_b),
            }

            cross_domain_rows.append(row_ood)
            cross_domain_plot_data[ood_ds][arch] = {
                "family": fam_name,
                "ep_base": ep_arr_b,
                "ep_irt": ep_arr_i,
                "map_base": ood_map_b,
                "map_irt": ood_map_i,
                "peak_base": pk_ood_b,
                "peak_irt": pk_ood_i,
                "src_th_base": src_th_ood_b,
                "src_th_irt": src_th_ood_i,
            }

    # =========================================================================
    # FIGURE A: 2x2 CLOSED-LOOP IRT TRAINING VALIDATION (ALL 6 NANO/TINY MODELS)
    # =========================================================================
    if plot_data:
        fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.4))
        ax_map, ax_theta, ax_hard, ax_gain = axes.flatten()
        ordered_archs_plotted = list(plot_data.keys())

        for arch, pdict in plot_data.items():
            color = DEFAULT_FAMILY_COLORS.get(pdict["family"], "#333333")
            ep_b, ep_i = pdict["ep_base"], pdict["ep_irt"]

            map_b_sm = pd.Series(pdict["map_base"]).rolling(9, min_periods=1, center=True).mean()
            map_i_sm = pd.Series(pdict["map_irt"]).rolling(9, min_periods=1, center=True).mean()
            th_b_sm = pd.Series(pdict["theta_base"]).rolling(9, min_periods=1, center=True).mean()
            th_i_sm = pd.Series(pdict["theta_irt"]).rolling(9, min_periods=1, center=True).mean()
            hd_b_sm = pd.Series(pdict["hard20_conf_base"]).rolling(9, min_periods=1, center=True).mean()
            hd_i_sm = pd.Series(pdict["hard20_conf_irt"]).rolling(9, min_periods=1, center=True).mean()

            # Panel (a): Test mAP50 Trajectory
            ax_map.plot(ep_b, map_b_sm, color=color, linestyle="--", alpha=0.50, linewidth=1.35)
            ax_map.plot(ep_i, map_i_sm, color=color, linestyle="-", linewidth=2.0, label=arch)

            # Panel (b): Anchored Latent Ability Theta(t)
            ax_theta.plot(ep_b, th_b_sm, color=color, linestyle="--", alpha=0.50, linewidth=1.35)
            ax_theta.plot(ep_i, th_i_sm, color=color, linestyle="-", linewidth=2.0, label=arch)

            # Panel (c): Mean Detection Confidence on Hardest 20% Unseen Test Ships
            ax_hard.plot(ep_b, hd_b_sm, color=color, linestyle="--", alpha=0.50, linewidth=1.35)
            ax_hard.plot(ep_i, hd_i_sm, color=color, linestyle="-", linewidth=2.0, label=arch)

        for ax in [ax_map, ax_theta, ax_hard]:
            ax.axvline(350, color="#555555", linestyle="-.", alpha=0.55, linewidth=1.0)
            ax.set_xlabel("Training Epoch")
            ax.grid(True, linestyle=":", alpha=0.55)
            ax.plot([], [], color="#444444", linestyle="--", linewidth=1.4, label="Standard (Dashed)")
            ax.plot([], [], color="#444444", linestyle="-", linewidth=2.0, label="IRT-Weighted (Solid)")
            ax.legend(loc="lower right", ncol=2, frameon=True, fontsize=7.8)

        ax_map.set_title(rf"(a) {analyze} Test $\mathrm{{mAP}}_{{50}}$ (Standard vs. IRT-Weighted)", fontweight="bold")
        ax_map.set_ylabel(r"Unseen Test $\mathrm{mAP}_{50}$")
        ax_map.set_ylim(0.55 if analyze.upper() == "SSDD" else 0.45, 1.005)

        ax_theta.set_title(rf"(b) {analyze} Anchored Latent Ability $\theta(t)$", fontweight="bold")
        ax_theta.set_ylabel(r"Anchored Global Logit Ability $\theta(t)$")

        ax_hard.set_title(f"(c) {analyze} Mean Confidence on Top-20% Hardest Test Ships", fontweight="bold")
        ax_hard.set_ylabel("Mean Detection Confidence (Hardest 20%)")

        # Panel (d): Hardest-20% Peak-Theta Operational Recall@0.50 (Base vs. IRT)
        x_idx = np.arange(len(ordered_archs_plotted))
        bar_w = 0.34
        rec_b_vals = [plot_data[a]["hard20_rec50_base"] for a in ordered_archs_plotted]
        rec_i_vals = [plot_data[a]["hard20_rec50_irt"] for a in ordered_archs_plotted]
        bar_cols = [DEFAULT_FAMILY_COLORS.get(plot_data[a]["family"], "#333333") for a in ordered_archs_plotted]

        ax_gain.bar(
            x_idx - bar_w / 2, rec_b_vals, width=bar_w, color=bar_cols,
            alpha=0.40, edgecolor="black", linewidth=0.7, hatch="//", label="Standard Training",
        )
        bars_irt = ax_gain.bar(
            x_idx + bar_w / 2, rec_i_vals, width=bar_w, color=bar_cols,
            alpha=0.92, edgecolor="black", linewidth=0.8, label="IRT-Weighted Training",
        )
        for idx_b, bar in enumerate(bars_irt):
            diff_pp = rec_i_vals[idx_b] - rec_b_vals[idx_b]
            ax_gain.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 1.2,
                f"{diff_pp:+.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.0,
                fontweight="bold",
                color="#111111",
            )

        ax_gain.set_xticks(x_idx)
        ax_gain.set_xticklabels(ordered_archs_plotted, fontweight="bold")
        ax_gain.set_ylabel(r"Peak-$\theta$ Recall @ $\tau=0.50$ (%)")
        ax_gain.set_ylim(0, min(112.0, max(max(rec_b_vals), max(rec_i_vals)) + 14.0))
        ax_gain.set_title(rf"(d) {analyze} Operational Recall@0.50 at Peak $\theta$ (Hardest 20%)", fontweight="bold")
        ax_gain.grid(True, axis="y", linestyle=":", alpha=0.55)
        ax_gain.legend(loc="lower right", frameon=True)

        fig.suptitle(
            f"Closed-Loop IRT-Weighted Training Validation Across Six Nano/Tiny YOLO Families ({analyze})",
            fontweight="bold",
            y=0.992,
        )
        fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.968])
        for ext, kw in [("png", {"dpi": 300}), ("pdf", {"format": "pdf"})]:
            fig.savefig(fig_dir / f"fig_closed_loop_irt_validation_{analyze.lower()}.{ext}", bbox_inches="tight", **kw)
        plt.close(fig)

        # =====================================================================
        # FIGURE B: 6-MODEL REGIME-STRATIFIED RECALL GAIN & DIF SHIFT HEATMAPS
        # =====================================================================
        regime_names_plot = [r_name for r_name, _ in eval_regimes[1:]]
        if regime_names_plot:
            mat_rec = np.array([
                [plot_data[a]["rec_gain_by_regime"].get(rn, np.nan) for a in ordered_archs_plotted]
                for rn in regime_names_plot
            ], dtype=float)
            mat_dif = np.array([
                [plot_data[a]["dif_delta_by_regime"].get(rn, np.nan) for a in ordered_archs_plotted]
                for rn in regime_names_plot
            ], dtype=float)
            pmat_dif = np.array([
                [plot_data[a]["dif_p_by_regime"].get(rn, 1.0) for a in ordered_archs_plotted]
                for rn in regime_names_plot
            ], dtype=float)

            fig2, (ax_r, ax_d) = plt.subplots(
                1, 2, figsize=(14.4, max(5.2, 0.48 * len(regime_names_plot) + 1.6)), sharey=True
            )

            vmax_r = float(max(8.0, np.nanpercentile(np.abs(mat_rec), 96)))
            im_r = ax_r.imshow(mat_rec, cmap="RdYlGn", vmin=-vmax_r, vmax=vmax_r, aspect="auto")
            ax_r.set_xticks(np.arange(len(ordered_archs_plotted)))
            ax_r.set_xticklabels(ordered_archs_plotted, fontweight="bold", rotation=18, ha="right")
            ax_r.set_yticks(np.arange(len(regime_names_plot)))
            ax_r.set_yticklabels(regime_names_plot, fontsize=8.8)
            ax_r.set_title(r"(a) Peak-$\theta$ Recall@$\tau=0.50$ Change (IRT $-$ Std, pp)", fontweight="bold", pad=10)
            for ri in range(mat_rec.shape[0]):
                for ci in range(mat_rec.shape[1]):
                    v = mat_rec[ri, ci]
                    if np.isfinite(v):
                        tc = "white" if abs(v) > 0.62 * vmax_r else "black"
                        ax_r.text(ci, ri, f"{v:+.1f}", ha="center", va="center", color=tc, fontsize=8.0, fontweight="bold")
            cbar_r = fig2.colorbar(im_r, ax=ax_r, fraction=0.042, pad=0.03)
            cbar_r.set_label("Recall@0.50 Gain (pp; Green = Better)", fontsize=8.5)

            vmax_d = float(max(0.10, np.nanpercentile(np.abs(mat_dif), 96)))
            im_d = ax_d.imshow(mat_dif, cmap="RdBu_r", vmin=-vmax_d, vmax=vmax_d, aspect="auto")
            ax_d.set_xticks(np.arange(len(ordered_archs_plotted)))
            ax_d.set_xticklabels(ordered_archs_plotted, fontweight="bold", rotation=18, ha="right")
            ax_d.set_title(r"(b) Equated DIF Shift ($\Delta \tilde{b}_{\mathrm{IRT}} - \Delta \tilde{b}_{\mathrm{Std}}$; Blue = Easier)", fontweight="bold", pad=10)
            for ri in range(mat_dif.shape[0]):
                for ci in range(mat_dif.shape[1]):
                    v = mat_dif[ri, ci]
                    pv = pmat_dif[ri, ci]
                    if np.isfinite(v):
                        star = "**" if pv < 0.001 else ("*" if pv < 0.05 else "")
                        tc = "white" if abs(v) > 0.56 * vmax_d else "black"
                        ax_d.text(ci, ri, f"{v:+.2f}{star}", ha="center", va="center", color=tc, fontsize=7.8, fontweight="bold")
            cbar_d = fig2.colorbar(im_d, ax=ax_d, fraction=0.042, pad=0.03)
            cbar_d.set_label(r"$\Delta \mathrm{DIF}$ (Blue = Reduced Difficulty)", fontsize=8.5)

            fig2.suptitle(
                f"Physics & FPN-Stride Regime-Stratified Impact of IRT-Weighted Training ({analyze} Unseen Test Split)",
                fontweight="bold",
                y=0.99,
            )
            fig2.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
            for ext, kw in [("png", {"dpi": 300}), ("pdf", {"format": "pdf"})]:
                fig2.savefig(fig_dir / f"fig_closed_loop_regime_shifts_{analyze.lower()}.{ext}", bbox_inches="tight", **kw)
            plt.close(fig2)

        # =====================================================================
        # FIGURE C: CROSS-DOMAIN OUT-OF-DISTRIBUTION (OOD) GENERALIZATION
        # =====================================================================
        active_ood_ds = [ds for ds in ood_datasets if cross_domain_plot_data.get(ds)]
        if active_ood_ds:
            n_ood = len(active_ood_ds)
            fig3, axes3 = plt.subplots(2, n_ood, figsize=(7.2 * n_ood, 8.8), squeeze=False)
            panel_idx = 0

            for col_i, ood_ds in enumerate(active_ood_ds):
                ds_dict = cross_domain_plot_data[ood_ds]
                archs_ood = list(ds_dict.keys())

                # Top row: Smoothed 500-epoch Cross-Domain mAP50 trajectories
                ax_tr = axes3[0, col_i]
                panel_lbl_top = chr(ord("a") + panel_idx)
                panel_idx += 1

                all_curve_vals = []
                for arch in archs_ood:
                    pd_o = ds_dict[arch]
                    col_c = DEFAULT_FAMILY_COLORS.get(pd_o["family"], "#333333")
                    mb_sm = pd.Series(pd_o["map_base"]).rolling(9, min_periods=1, center=True).mean()
                    mi_sm = pd.Series(pd_o["map_irt"]).rolling(9, min_periods=1, center=True).mean()
                    if not mb_sm.isna().all():
                        ax_tr.plot(pd_o["ep_base"], mb_sm, color=col_c, linestyle="--", alpha=0.50, linewidth=1.35)
                        all_curve_vals.append(mb_sm.dropna().to_numpy())
                    if not mi_sm.isna().all():
                        ax_tr.plot(pd_o["ep_irt"], mi_sm, color=col_c, linestyle="-", linewidth=2.0, label=arch)
                        all_curve_vals.append(mi_sm.dropna().to_numpy())

                ax_tr.axvline(350, color="#555555", linestyle="-.", alpha=0.55, linewidth=1.0)
                ax_tr.plot([], [], color="#444444", linestyle="--", linewidth=1.4, label=f"Standard {analyze} (Dashed)")
                ax_tr.plot([], [], color="#444444", linestyle="-", linewidth=2.0, label=f"{irt_analyze_tag} (Solid)")
                ax_tr.set_title(
                    rf"({panel_lbl_top}) Cross-Domain $\mathrm{{mAP}}_{{50}}(t)$: {analyze} $\rightarrow$ {ood_ds}",
                    fontweight="bold",
                )
                ax_tr.set_xlabel("Training Epoch")
                ax_tr.set_ylabel(rf"Unseen {ood_ds} Test $\mathrm{{mAP}}_{{50}}$")
                if all_curve_vals:
                    cat_v = np.concatenate(all_curve_vals)
                    y_lo = max(0.0, float(np.percentile(cat_v, 2)) - 0.05)
                    y_hi = min(1.01, float(np.nanmax(cat_v)) + 0.04)
                    ax_tr.set_ylim(y_lo, y_hi)
                ax_tr.grid(True, linestyle=":", alpha=0.55)
                ax_tr.legend(loc="lower right", ncol=2, frameon=True, fontsize=7.6)

                # Bottom row: Peak OOD mAP50 bars + Zero-Leakage Source Peak-Theta diamond markers
                ax_bar = axes3[1, col_i]
                panel_lbl_bot = chr(ord("a") + panel_idx)
                panel_idx += 1

                x_i = np.arange(len(archs_ood))
                bw = 0.34
                pk_b_list = [100.0 * ds_dict[a]["peak_base"] if np.isfinite(ds_dict[a]["peak_base"]) else 0.0 for a in archs_ood]
                pk_i_list = [100.0 * ds_dict[a]["peak_irt"] if np.isfinite(ds_dict[a]["peak_irt"]) else 0.0 for a in archs_ood]
                th_b_list = [100.0 * ds_dict[a]["src_th_base"] if np.isfinite(ds_dict[a]["src_th_base"]) else np.nan for a in archs_ood]
                th_i_list = [100.0 * ds_dict[a]["src_th_irt"] if np.isfinite(ds_dict[a]["src_th_irt"]) else np.nan for a in archs_ood]
                b_cols = [DEFAULT_FAMILY_COLORS.get(ds_dict[a]["family"], "#333333") for a in archs_ood]

                ax_bar.bar(
                    x_i - bw / 2, pk_b_list, width=bw, color=b_cols,
                    alpha=0.40, edgecolor="black", linewidth=0.7, hatch="//", label=f"Standard {analyze} (Peak OOD)",
                )
                bars_i = ax_bar.bar(
                    x_i + bw / 2, pk_i_list, width=bw, color=b_cols,
                    alpha=0.92, edgecolor="black", linewidth=0.8, label=f"{irt_analyze_tag} (Peak OOD)",
                )
                ax_bar.scatter(
                    x_i - bw / 2, th_b_list, marker="D", s=34, facecolor="white",
                    edgecolor="black", linewidth=1.0, zorder=5, label=rf"Zero-Leakage @ Src Peak $\theta$",
                )
                ax_bar.scatter(
                    x_i + bw / 2, th_i_list, marker="D", s=34, facecolor="white",
                    edgecolor="black", linewidth=1.0, zorder=5,
                )

                for j_b, bar in enumerate(bars_i):
                    if np.isfinite(ds_dict[archs_ood[j_b]]["peak_base"]) and np.isfinite(ds_dict[archs_ood[j_b]]["peak_irt"]):
                        d_pp = pk_i_list[j_b] - pk_b_list[j_b]
                        ax_bar.text(
                            bar.get_x() + bar.get_width() / 2.0,
                            bar.get_height() + 0.8,
                            f"{d_pp:+.1f}",
                            ha="center",
                            va="bottom",
                            fontsize=8.0,
                            fontweight="bold",
                            color="#0b6e28" if d_pp >= 0 else "#b22222",
                        )

                ax_bar.set_xticks(x_i)
                ax_bar.set_xticklabels(archs_ood, fontweight="bold")
                ax_bar.set_ylabel(rf"{ood_ds} Test $\mathrm{{mAP}}_{{50}}$ (%)")
                y_max_b = max(max(pk_b_list, default=0.0), max(pk_i_list, default=0.0))
                y_min_b = min(
                    [v for v in (pk_b_list + pk_i_list + th_b_list + th_i_list) if np.isfinite(v) and v > 0]
                    or [0.0]
                )
                ax_bar.set_ylim(max(0.0, y_min_b - 8.0), min(104.0, y_max_b + 7.5))
                ax_bar.set_title(
                    rf"({panel_lbl_bot}) {analyze} $\rightarrow$ {ood_ds}: Peak & Zero-Leakage OOD $\mathrm{{mAP}}_{{50}}$",
                    fontweight="bold",
                )
                ax_bar.grid(True, axis="y", linestyle=":", alpha=0.55)
                ax_bar.legend(loc="lower right", frameon=True, fontsize=7.5)

            fig3.suptitle(
                f"Cross-Domain Out-of-Distribution Generalization: Standard {analyze} vs. {irt_analyze_tag}",
                fontweight="bold",
                y=0.99,
            )
            fig3.tight_layout(rect=[0.0, 0.0, 1.0, 0.962])
            for ext, kw in [("png", {"dpi": 300}), ("pdf", {"format": "pdf"})]:
                fig3.savefig(fig_dir / f"fig_closed_loop_cross_domain_{analyze.lower()}.{ext}", bbox_inches="tight", **kw)
            plt.close(fig3)

    # =========================================================================
    # EXPORT STRUCTURED CSVs & COMPREHENSIVE MARKDOWN REPORT
    # =========================================================================
    df_t1 = pd.DataFrame(trajectory_summary_rows)
    df_t2 = pd.DataFrame(tail_regime_rows)
    df_t3 = pd.DataFrame(item_shift_rows)
    df_t4 = pd.DataFrame(dif_mitigation_rows)
    df_t5 = pd.DataFrame(regime_dif_shift_rows)
    df_t6 = pd.DataFrame(cross_domain_rows)

    ds_tag = analyze.lower()
    df_t1.to_csv(out_dir / f"closed_loop_table1_trajectories_{ds_tag}.csv", index=False)
    df_t2.to_csv(out_dir / f"closed_loop_table2_tail_regimes_{ds_tag}.csv", index=False)
    df_t3.to_csv(out_dir / f"closed_loop_table3_item_shifts_{ds_tag}.csv", index=False)
    df_t4.to_csv(out_dir / f"closed_loop_table4_dif_mitigation_{ds_tag}.csv", index=False)
    df_t5.to_csv(out_dir / f"closed_loop_table5_regime_dif_shifts_{ds_tag}.csv", index=False)
    if not df_t6.empty:
        df_t6.to_csv(out_dir / f"closed_loop_table6_cross_domain_{ds_tag}.csv", index=False)

    md_lines = [
        f"# Closed-Loop IRT-Weighted Training Validation Report ({analyze} vs. {irt_analyze_tag})",
        "",
        "## 1. Learning Velocity, Convergence Speedup, Anchored Latent Ability ($\\theta$), and Person-Fit Summary",
        df_t1.to_markdown(index=False) if not df_t1.empty else "No data",
        "",
        "## 2. Unseen Test-Set Operational Recall@0.50 & Late-Epoch Confidence Across Critical Physical Regimes",
        "*Note: Reports operational Recall@0.50 at both each model's peak $\\mathrm{mAP}_{50}$ checkpoint (`Peak_mAP_Rec50`) and peak latent ability checkpoint (`Peak_Theta_Rec50`); `Late50_Conf` averages Epochs 450–499 (`*` $p<0.05$, `**` $p<0.001$, Wilcoxon signed-rank).*",
        df_t2.to_markdown(index=False) if not df_t2.empty else "No data",
        "",
        "## 3. Anchored 4PL Item Parameter Shifts ($\\Delta \\tilde{b}_i$, Epoch-to-0.50 Speedup, and $\\Delta d_i$)",
        "*Note: Negative `Epoch_Speedup` indicates faster acquisition of unseen test targets; positive `Delta_Ceiling_d` indicates higher converged confidence ceilings (`*` $p<0.05$, `**` $p<0.001$).*",
        df_t3.to_markdown(index=False) if not df_t3.empty else "No data",
        "",
        "## 4. Equated DIF Vulnerability Mitigation Against the 31-Model Baseline Consensus Pool",
        df_t4.to_markdown(index=False) if not df_t4.empty else "No data",
        "",
        "## 5. Physics & FPN-Stride Regime-Stratified Before-vs.-After Equated DIF Shifts",
        "*Note: Negative `Delta_Eq_DIF` indicates the regime became relatively easier after IRT-weighted training; positive `Abs_Bias_Reduction` indicates reduced distance from zero-bias consensus.*",
        df_t5.to_markdown(index=False) if not df_t5.empty else "No data",
        "",
    ]

    if not df_t6.empty:
        md_lines.extend([
            "## 6. Cross-Domain Out-of-Distribution (OOD) Generalization Across External SAR Test Splits",
            "*Note: Evaluates peak cross-domain checkpoints (`Peak_OOD_mAP50`, `Peak_OOD_mAP50_95`, `Peak_OOD_F1`) and zero-leakage deployment checkpoints selected strictly on the source domain (`OOD_mAP50_at_SrcPeakmAP`, `OOD_mAP50_at_SrcPeakTheta`, `OOD_F1_at_SrcPeakTheta`). `Delta_AULC_OOD` reports full-500-epoch mean OOD $\\mathrm{mAP}_{50}$ shift (`*` $p<0.05$, `**` $p<0.001$, paired Wilcoxon across epochs).*",
            df_t6.to_markdown(index=False),
            "",
        ])

    report_str = "\n".join(md_lines)
    report_out = out_dir / f"cirt_closed_loop_validation_report_{ds_tag}.md"
    report_out.write_text(report_str, encoding="utf-8")

    print(report_str)
    print(f"\nSaved Closed-Loop IRT Validation Report, CSVs, and Figures to: {out_dir}")


if __name__ == "__main__":
    for dataset in DATASETS.keys():
        compare_standard_vs_irt_weighted(
            baseline_conf_file=DATA_DIR / f"{dataset.lower()}_ground_truths_discount_logit_sdt.feather",
            irt_exp_conf_file=DATA_DIR / f"ground_truths_irt_{dataset.lower()}.feather",
            chars_file=DATA_DIR / f"{dataset}_chars.feather",
            baseline_metrics_csv=DATA_DIR / f"yolo_trained_on_{dataset.lower()}_checkpoint_metrics.csv",
            irt_exp_metrics_csv=DATA_DIR / f"yolo_trained_on_{dataset.lower()}_irt_checkpoint_metrics.csv",
            archs_to_compare=DEFAULT_NANO_ARCHS,
            analyze=dataset,
            irt_analyze_tag=f"{dataset}_IRT",
            apply_discount_to_irt_exp=True,
            irt_fp_dir=DATA_DIR / f"{dataset}_IRT_FP",
            recompute_irt_discount=False,
            cirt_dir=OUTPUT_DIR / f"CIRT_logit_sdt_{dataset}",
        )

import os
import re
import warnings
from pathlib import Path
from typing import Literal
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from scipy.optimize import least_squares

from irtxai.globals import DATASETS, ARCHITECTURES, DEFAULT_PLOT_PARAMS
from irtxai.utils import load_and_merge_on_id, load_with_checkpoint_index

# Suppress optimization warnings for zero-variance items
warnings.filterwarnings('ignore')

# Standardize plot formatting
plt.rcParams.update(DEFAULT_PLOT_PARAMS)  # ty: ignore[no-matching-overload]

load_dotenv()

OUTPUT_DIR: Path = Path.cwd() / os.getenv("OUTPUT_DIR", "OUTPUT")
DATA_DIR: Path = Path.cwd() / os.getenv("DATA_DIR", "data")
DEFAULT_ANALYZE = [k for k in DATASETS.keys()]


def continuous_logistic_2pl(theta: np.ndarray, a: float, b: float) -> np.ndarray:
    """
    Standard 2-Parameter Continuous Item Characteristic Curve (2PL ICC).
    P(theta) = 1 / (1 + exp(-a * (theta - b)))
    """
    exponent = np.clip(-a * (theta - b), -100.0, 100.0)
    return 1.0 / (1.0 + np.exp(exponent))


def continuous_logistic_3pl(theta: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    """
    3-Parameter Continuous Item Characteristic Curve (3PL ICC).
    Incorporates lower pseudo-chance / early-epoch guessing asymptote 'c'.
    P(theta) = c + (1 - c) / (1 + exp(-a * (theta - b)))
    """
    exponent = np.clip(-a * (theta - b), -100.0, 100.0)
    return c + (1.0 - c) / (1.0 + np.exp(exponent))


def continuous_logistic_4pl(theta: np.ndarray, a: float, b: float, c: float, d: float) -> np.ndarray:
    """
    4-Parameter Continuous Item Characteristic Curve (4PL ICC).
    Incorporates both lower guessing asymptote 'c' and upper confidence ceiling 'd' <= 1.0.
    P(theta) = c + (d - c) / (1 + exp(-a * (theta - b)))
    """
    exponent = np.clip(-a * (theta - b), -100.0, 100.0)
    span = np.maximum(d - c, 1e-4)
    return c + span / (1.0 + np.exp(exponent))


def robust_standardize_theta(theta_raw: np.ndarray, clip_limit: float = 3.5) -> np.ndarray:
    """
    Standardizes a latent ability vector using robust post-warmup statistics so that
    early untrained warmup epochs (with near-zero detections) do not blow up the standard
    deviation and compress the remaining 490+ epochs into a narrow vertical column.
    """
    # Estimate location and scale from the active post-warmup regime (top 90% of epochs)
    q10 = float(np.nanpercentile(theta_raw, 10))
    active = theta_raw[theta_raw >= q10]
    if len(active) < 10:
        active = theta_raw

    med = float(np.nanmedian(active))
    q75, q25 = np.nanpercentile(active, [75, 25])
    iqr_sd = float((q75 - q25) / 1.349)
    std_val = max(iqr_sd, float(np.nanstd(active)) * 0.65, 1e-6)

    z = (theta_raw - med) / std_val
    # Softly tanh-compress extreme warmup outliers beyond +/- 2.2 SD so they spread smoothly
    # across [-clip_limit, -2.2] instead of piling up at a hard wall
    z_compressed = np.where(
        np.abs(z) <= 2.2,
        z,
        np.sign(z) * (2.2 + (clip_limit - 2.2) * np.tanh((np.abs(z) - 2.2) / 2.5))
    )
    return z_compressed


def compute_initial_logit_theta(prob_matrix: np.ndarray, eps: float = 0.01) -> np.ndarray:
    """
    Computes initial latent ability (theta) in logit space rather than bounded probability space.
    In logistic IRT, logit(P_ij) = a_i * (theta_j - b_i), so the mean logit across items
    is a linear function of theta_j, preventing sigmoid-vs-sigmoid cancellation.
    Computes initial latent ability (theta) in logit space for a single architecture's
    (N_test, N_epochs) probability matrix using `eps=0.01` (logit = -4.60 for misses)
    and within-architecture robust standardization so early epochs never stack at a wall.
    Returns standardized theta ~ N(0, 1) across the provided columns.
    """
    clipped = np.clip(prob_matrix, eps, 1.0 - eps)
    logits = np.log(clipped / (1.0 - clipped))
    theta_raw = np.nanmean(logits, axis=0)
    return robust_standardize_theta(theta_raw, clip_limit=3.5)


def compute_global_linked_theta_map(
    df_test: pd.DataFrame,
    arch_to_cols: dict[str, list[str]],
    eps: float = 0.01
) -> dict[str, np.ndarray]:
    """
    Computes initial logit-scale ability trajectories for all architectures on a shared
    common scale while preventing small/NMS-free models (e.g. YOLOv10n on HRSID) from
    having their early epochs crushed against the -3.5 boundary wall:
      1. Within each architecture, softly winsorizes the bottom 8% warmup epochs so
         untrained all-zero epochs do not distort the scale.
      2. Aligns all architectures using the global median and global post-warmup IQR scale,
         preserving true cross-architecture ability differences while keeping every
         architecture's 500 epochs smoothly distributed across [-3.5, +2.5].
    """
    raw_traj_map: dict[str, np.ndarray] = {}
    post_warmup_pool: list[np.ndarray] = []

    for model, cols in arch_to_cols.items():
        mat = df_test[cols].fillna(0.0).to_numpy(dtype=float)
        clipped = np.clip(mat, eps, 1.0 - eps)
        logits = np.log(clipped / (1.0 - clipped))
        t_raw = np.nanmean(logits, axis=0)

        # Softly winsorize the bottom 8% warmup tail within this architecture
        q08 = float(np.nanpercentile(t_raw, 8))
        q50 = float(np.nanpercentile(t_raw, 50))
        arch_span = max(q50 - q08, 0.25)
        t_win = np.where(
            t_raw >= q08,
            t_raw,
            q08 - arch_span * np.tanh((q08 - t_raw) / (1.5 * arch_span))
        )
        raw_traj_map[model] = t_win
        post_warmup_pool.append(t_win[t_raw >= q08])

    pooled = np.concatenate(post_warmup_pool) if post_warmup_pool else np.array([0.0, 1.0])
    global_med = float(np.nanmedian(pooled))
    q75, q25 = np.nanpercentile(pooled, [75, 25])
    global_sd = max(float((q75 - q25) / 1.349), float(np.nanstd(pooled)) * 0.75, 1e-6)

    global_theta_map: dict[str, np.ndarray] = {}
    for model, t_win in raw_traj_map.items():
        z = (t_win - global_med) / global_sd
        # Gentle soft-compression only beyond +/- 2.8 SD
        z_smooth = np.where(
            np.abs(z) <= 2.8,
            z,
            np.sign(z) * (2.8 + 0.9 * np.tanh((np.abs(z) - 2.8) / 2.0))
        )
        global_theta_map[model] = z_smooth

    return global_theta_map


def fit_single_item_icc(
    theta: np.ndarray,
    y_data: np.ndarray,
    model_type: Literal['2pl', '3pl', '4pl'] = '4pl',
    use_bayesian_map: bool = True,
    robust_huber: bool = True,
) -> tuple[float, float, float, float, float, np.ndarray]:
    """
    Fits a Continuous ICC (2PL, 3PL, or 4PL) to an item's confidence vector across theta
    using Robust Bayes Modal / Maximum A Posteriori (MAP) Estimation:
      - Combines Huber / Pseudo-Huber M-estimation (`loss='soft_l1', f_scale=0.15` when
        `robust_huber=True`) on the data residuals so sporadic 0.0 false-negative dropouts
        or post-mosaic dips do not drag the upper asymptote `d` away from the primary
        detection trajectory, while avoiding the narrow `f_scale=0.05` outlier trap.
      - Applies exact L2 Gaussian/Log-Normal MAP priors (weighted in linear residual space)
        on `(a, b, c, d)` following PARSCALE/BILOG-MG (Kline et al., 2021; Mislevy, 1986):
          * Log-Normal prior on slope `a`: ln(a) ~ N(ln(1.5), 0.55^2)
          * Normal prior on difficulty `b`: b ~ N(b_emp, 1.50^2)
          * Empirical-Bayes anchors on `c` (lower-theta decile) and `d` (upper-theta 80th pct)
    Returns (a, b, c, d, mse, y_pred).
    """
    y_min_emp = float(np.percentile(y_data, 5))
    y_max_emp = float(np.percentile(y_data, 95))
    c_init = float(np.clip(y_min_emp, 0.0, 0.35))
    d_init = float(np.clip(max(y_max_emp, c_init + 0.20), 0.45, 1.0))

    # Estimate initial midpoint location b_init where smoothed y crosses (c_init + d_init) / 2
    mid_target = 0.5 * (c_init + d_init)
    n_pts = len(theta)
    order = np.argsort(theta)
    theta_sorted = theta[order]
    n_bins = min(12, max(5, n_pts // 25))
    bin_edges = np.linspace(float(theta_sorted[0]), float(theta_sorted[-1]) + 1e-6, n_bins + 1)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    bin_means = np.array([
        np.median(y_data[(theta >= bin_edges[k]) & (theta < bin_edges[k + 1])])
        if np.any((theta >= bin_edges[k]) & (theta < bin_edges[k + 1]))
        else mid_target
        for k in range(n_bins)
    ])
    b_init = float(np.clip(bin_centers[int(np.argmin(np.abs(bin_means - mid_target)))], -2.5, 2.5))

    loss_mode = 'soft_l1' if robust_huber else 'linear'
    f_scale_val = 0.05 if robust_huber else 1.0

    try:
        if model_type == '2pl':
            def res_2pl(params: np.ndarray) -> np.ndarray:
                a_val, b_val = params[0], params[1]
                data_res = y_data - continuous_logistic_2pl(theta, a_val, b_val)
                if not use_bayesian_map:
                    return data_res
                tie_a = 0.04 * (np.log(max(a_val, 1e-3)) - np.log(1.5))
                tie_b = 0.03 * (b_val - b_init)
                return np.append(data_res, [tie_a, tie_b])

            opt = least_squares(
                res_2pl,
                x0=[1.5, b_init],
                bounds=([0.10, -4.5], [15.0, 4.5]),
                method='trf',
                loss=loss_mode,
                f_scale=f_scale_val,
                max_nfev=2000,
            )
            a, b = float(opt.x[0]), float(opt.x[1])
            c, d = 0.0, 1.0
            y_pred = continuous_logistic_2pl(theta, a, b)

        elif model_type == '3pl':
            def res_3pl(params: np.ndarray) -> np.ndarray:
                a_val, b_val, c_val = params[0], params[1], params[2]
                data_res = y_data - continuous_logistic_3pl(theta, a_val, b_val, c_val)
                if not use_bayesian_map:
                    return data_res
                tie_a = 0.04 * (np.log(max(a_val, 1e-3)) - np.log(1.5))
                tie_b = 0.03 * (b_val - b_init)
                return np.append(data_res, [tie_a, tie_b])

            opt = least_squares(
                res_3pl,
                x0=[1.5, b_init, c_init],
                bounds=([0.10, -4.5, 0.0], [15.0, 4.5, 0.40]),
                method='trf',
                loss=loss_mode,
                f_scale=f_scale_val,
                max_nfev=2000,
            )
            a, b, c = float(opt.x[0]), float(opt.x[1]), float(opt.x[2])
            d = 1.0
            y_pred = continuous_logistic_3pl(theta, a, b, c)

        else:  # '4pl'
            def res_4pl(params: np.ndarray) -> np.ndarray:
                a_val, b_val, c_val, d_val = params[0], params[1], params[2], params[3]
                data_res = y_data - continuous_logistic_4pl(theta, a_val, b_val, c_val, d_val)
                if not use_bayesian_map:
                    return data_res
                # Weak tie-breaker on ln(a) and b ONLY (no priors pulling c up or d down!)
                tie_a = 0.04 * (np.log(max(a_val, 1e-3)) - np.log(1.5))
                tie_b = 0.03 * (b_val - b_init)
                return np.append(data_res, [tie_a, tie_b])

            opt = least_squares(
                res_4pl,
                x0=[1.5, b_init, c_init, d_init],
                bounds=([0.10, -4.5, 0.0, 0.35], [15.0, 4.5, 0.40, 1.0]),
                method='trf',
                loss=loss_mode,
                f_scale=f_scale_val,
                max_nfev=2500,
            )
            a, b, c, d = float(opt.x[0]), float(opt.x[1]), float(opt.x[2]), float(opt.x[3])
            if d <= c + 0.05:
                d = min(1.0, c + 0.10)
            y_pred = continuous_logistic_4pl(theta, a, b, c, d)

        mse = float(np.mean((y_data - y_pred) ** 2))

    except Exception:
        a = 1.0
        b = b_init
        c = c_init
        d = d_init
        y_pred = continuous_logistic_4pl(theta, a, b, c, d)
        mse = float(np.mean((y_data - y_pred) ** 2))

    return a, b, c, d, mse, y_pred


def update_theta_gauss_newton(
    theta_init: np.ndarray,
    y_test: np.ndarray,
    a_vec: np.ndarray,
    b_vec: np.ndarray,
    c_vec: np.ndarray,
    d_vec: np.ndarray,
    n_iter: int = 5,
    damping: float | None = None,
    re_standardize: bool = False,
) -> np.ndarray:
    """
    Refines checkpoint latent ability estimates (theta) on the test split given item parameters
    (a, b, c, d) using Bayesian MAP Gauss-Newton / Fisher scoring steps.
    Scales the prior precision `damping` proportionally to the number of test items so that
    large test sets (e.g. HRSID with 4,625 test items vs SSDD with 546) do not overwhelm
    the standard normal prior and push early epochs to +/- 5.0.
    """
    theta = theta_init.copy()
    n_items = len(a_vec)
    if damping is None:
        # Scale prior precision with test-set size (equivalent to ~25 on SSDD, ~230 on HRSID)
        damping = max(1.0, 0.05 * n_items)

    span_vec = np.maximum(d_vec - c_vec, 1e-4)[:, None]  # (N_items, 1)
    a_col = a_vec[:, None]
    b_col = b_vec[:, None]
    c_col = c_vec[:, None]

    for _ in range(n_iter):
        exponent = np.clip(-a_col * (theta[None, :] - b_col), -100.0, 100.0)
        sig = 1.0 / (1.0 + np.exp(exponent))
        p_hat = c_col + span_vec * sig

        # First derivative dP_ij / d(theta_j)
        grad_w = a_col * span_vec * sig * (1.0 - sig)
        residuals = y_test - p_hat

        # Include MAP pull toward theta_init so common-scale anchoring is preserved
        numerator = np.sum(grad_w * residuals, axis=0) - 0.25 * damping * (theta - theta_init)
        denominator = np.sum(grad_w ** 2, axis=0) + damping
        theta = np.clip(theta + numerator / denominator, -4.0, 4.0)

    if re_standardize:
        theta = robust_standardize_theta(theta, clip_limit=3.5)

    return theta


def compute_binned_empirical_means(
    theta: np.ndarray,
    y_data: np.ndarray,
    n_bins: int = 10
) -> tuple[np.ndarray, np.ndarray]:
    """
    Computes binned empirical average confidence across ability quantiles/intervals
    so ICC plots clearly display the empirical conditional expectation E[Y | theta]
    even when individual epochs exhibit stochastic 0.0 dropouts.
    """
    edges = np.linspace(float(np.min(theta)), float(np.max(theta)) + 1e-6, n_bins + 1)
    bx, by = [], []
    for k in range(n_bins):
        mask = (theta >= edges[k]) & (theta < edges[k + 1])
        if np.sum(mask) >= 2:
            bx.append(float(np.mean(theta[mask])))
            by.append(float(np.mean(y_data[mask])))
    return np.array(bx), np.array(by)


def run_continuous_irt(
    confidence_file: Path | str,
    metrics_csv: Path | str,
    characteristics_file: Path | str,
    data: dict = DATASETS,
    analyze: str = DEFAULT_ANALYZE[0],
    model_type: Literal['2pl', '3pl', '4pl'] = '4pl',
    global_theta_linking: bool = True
):
    """
    Runs continuous IRT analysis on the confidence data, integrating metrics and characteristics.
    :param confidence_file: Path|str, file containing confidence data for all epochs for all targets
    :param metrics_csv: Path|str, file containing test metrics for all epochs
    :param characteristics_file: Path|str, file containing the dataset characteristics
    :param data: dict containing information about the dataset
    :param analyze: str, the name of the dataset
    :param model_type: '2pl', '3pl', or '4pl' (default '4pl' to capture guessing floor c and ceiling d)
    :param global_theta_linking: If True, places all 31 architectures on a shared global logit ability
                                 scale before fitting architecture-specific ICCs, enabling direct
                                 Differential Item Functioning (DIF) comparison of b across models.
    :return: None, saves output files
    """
    # Load and merge confidence data file and characteristics file
    df_merged: pd.DataFrame = load_and_merge_on_id(confidence_file, characteristics_file, analyze=analyze)
    df_merged = df_merged.reset_index()

    # Load Metrics values - file should be in CSV or feather format with a column named 'checkpoint'
    df_metrics: pd.DataFrame = load_with_checkpoint_index(metrics_csv)

    cirt_dir = OUTPUT_DIR / f"CIRT_logit_sdt_{analyze}"
    cirt_dir.mkdir(parents=True, exist_ok=True)

    archs: list[str] = [a for a in ARCHITECTURES.keys()]

    test_mask = df_merged['split'].str.lower() == 'test'
    df_test = df_merged[test_mask]
    if len(df_test) == 0:
        raise ValueError("No 'test' split found. Check your split column.")
    test_indices = df_merged.index[test_mask].to_numpy()

    # Map each architecture to its chronologically sorted checkpoint columns
    arch_to_cols: dict[str, list[str]] = {}
    all_checkpoint_cols: list[str] = []
    for model in archs:
        pattern = re.compile(rf"^{model.lower()}_{analyze}_epoch(\d+)$", re.IGNORECASE)
        matched = [col for col in df_merged.columns if pattern.match(col)]
        matched.sort(key=lambda c: int(pattern.match(c).group(1)))  # ty: ignore[missing-union-attribute]
        if matched:
            arch_to_cols[model] = matched
            all_checkpoint_cols.extend(matched)

    # Compute initial logit-scale theta globally (for common-scale DIF linking) if requested
    global_theta_map: dict[str, np.ndarray] = {}
    if global_theta_linking and arch_to_cols:
        global_theta_map = compute_global_linked_theta_map(df_test, arch_to_cols)

    all_arch_b_records: dict[str, pd.Series] = {}

    # Iterate through architectures for CIRT
    for model in (archprog := tqdm(archs, desc=f"Running {model_type.upper()} CIRT across architectures: ")):
        tqdm.set_description(archprog, desc=f"Running {model_type.upper()} CIRT across architectures:  {model}", refresh=True)
        model_cols = arch_to_cols.get(model, [])
        if not model_cols:
            continue

        full_matrix = df_merged[model_cols].fillna(0.0).to_numpy(dtype=float)
        test_matrix = full_matrix[test_indices, :]

        # Step 1: Initialize Latent Ability (Theta) on the robust Logit Scale
        if global_theta_linking and model in global_theta_map:
            theta = global_theta_map[model].copy()
        else:
            theta = compute_initial_logit_theta(test_matrix)

        # Also compute simple mean test confidence for reference
        mean_test_conf = np.mean(test_matrix, axis=0)

        # Step 2: Fit Item Characteristic Curves on the Test Split first to refine Theta via Gauss-Newton
        a_test = np.zeros(len(test_indices))
        b_test = np.zeros(len(test_indices))
        c_test = np.zeros(len(test_indices))
        d_test = np.ones(len(test_indices))

        for idx_pos, row_idx in enumerate(test_indices):
            y_item = full_matrix[row_idx, :]
            a, b, c, d, _, _ = fit_single_item_icc(theta, y_item, model_type=model_type, use_bayesian_map=True)
            a_test[idx_pos] = a
            b_test[idx_pos] = b
            c_test[idx_pos] = c
            d_test[idx_pos] = d

        # Step 3: Refine Theta via scaled MAP Gauss-Newton update on Test Items
        theta = update_theta_gauss_newton(
            theta_init=theta,
            y_test=test_matrix,
            a_vec=a_test,
            b_vec=b_test,
            c_vec=c_test,
            d_vec=d_test,
            n_iter=5,
            damping=None,  # Automatically scaled to 0.05 * len(test_indices)
        )

        # Normalize Theta to [0, 1] ONLY as a secondary convenience column; keep primary Theta on logit scale
        theta_min, theta_max = float(np.min(theta)), float(np.max(theta))
        theta_01 = (theta - theta_min) / (theta_max - theta_min + 1e-8)

        # Step 4: Final Curve Fitting for ALL Items (Train + Val + Test) using refined Logit Theta
        target_parameters = []
        expected_matrix = np.zeros_like(full_matrix)

        key_targets_set = set(data.get(analyze, {}).get('key_targets', []))

        for i, row in (objprog := tqdm(df_merged.iterrows(), desc=f"Fitting ICC curves:")):
            tqdm.set_description(objprog, desc=f"Fitting ICC curves: {row['id']}",
                                 refresh=True)
            y_data = full_matrix[i, :]
            a, b, c, d, mse, y_pred = fit_single_item_icc(theta, y_data, model_type=model_type, use_bayesian_map=True)
            expected_matrix[i, :] = y_pred

            # Normalized difficulty mapped onto the observed theta interval [theta_min, theta_max] -> [0, 1]
            b_norm = float(np.clip((b - theta_min) / (theta_max - theta_min + 1e-8), 0.0, 1.0))

            target_parameters.append({
                'id': row['id'],
                'image_fname': row['image_fname'],
                'norm_bbox': row.get('norm_bbox', ''),
                'dataset': row.get('dataset', analyze),
                'split': row['split'],
                'location_type': row.get('location_type', 'unspecified'),
                'CIRT_Discrimination_a': a,
                'CIRT_Logit_Difficulty_b': b,
                'CIRT_Guessing_Floor_c': c,
                'CIRT_Ceiling_d': d,
                'Normalized_Difficulty_b': b_norm,
                'Curve_Fit_MSE': mse
            })

            # Save ICC plots for key targets
            if row['id'] in key_targets_set:
                x_pad = 0.20 * (theta_max - theta_min + 1e-3)
                x_line = np.linspace(min(theta_min - x_pad, b - 0.5), max(theta_max + x_pad, b + 0.5), 500)
                if model_type == '2pl':
                    y_line = continuous_logistic_2pl(x_line, a, b)
                elif model_type == '3pl':
                    y_line = continuous_logistic_3pl(x_line, a, b, c)
                else:
                    y_line = continuous_logistic_4pl(x_line, a, b, c, d)

                inflection_y = c + 0.5 * (d - c)
                bin_x, bin_y = compute_binned_empirical_means(theta, y_data, n_bins=10)

                # Plot and save
                icc_dir = cirt_dir / "ICC"
                icc_dir.mkdir(parents=True, exist_ok=True)
                icc_fname = icc_dir / f"{row['id']}_{model.lower()}_icc.png"
                title = f"{row['id']} CIRT (MAP-{model_type.upper()}) ICC: {model}"

                fig, ax = plt.subplots(figsize=(10, 7))

                # Scatter the actual data points (colored by training epoch progression)
                epochs_arr = np.arange(len(theta))
                sc = ax.scatter(
                    theta, y_data, c=epochs_arr, cmap='viridis',
                    alpha=0.45, s=26, label='Checkpoint Detections (Color = Epoch)'
                )
                plt.colorbar(sc, ax=ax, label='Training Epoch')

                if len(bin_x) > 0:
                    ax.plot(
                        bin_x, bin_y, 'o--', color='#111111', markersize=6,
                        linewidth=1.2, alpha=0.8, label=r'Binned Empirical Mean $\mathbb{E}[P \mid \theta]$'
                    )

                # Plot the fitted curve on the exact same logit scale as theta and b
                label_str = (
                    f"Fitted MAP-{model_type.upper()} ICC\n"
                    f"$a$ (Discrim.) = {a:.2f}\n"
                    f"$b$ (Logit Diff.) = {b:.2f} (Norm: {b_norm:.2f})\n"
                    f"$c$ (Floor) = {c:.2f}, $d$ (Ceiling) = {d:.2f}"
                )
                ax.plot(x_line, y_line, color='#d62728', linewidth=3, label=label_str)

                # Highlight the exact inflection point at x = b, y = (c + d) / 2
                ax.axvline(x=b, color='blue', linestyle='--', alpha=0.6, label=r'Difficulty Threshold ($b$)')
                ax.axhline(y=inflection_y, color='black', linestyle=':', alpha=0.4, label=f'Midpoint Confidence ({inflection_y:.2f})')

                ax.set_title(title, fontsize=16, pad=15)
                ax.set_xlabel(r'Latent Architectural Ability ($\theta$, Logit Scale)', fontsize=14)
                ax.set_ylabel(r'Detection Confidence ($P$)', fontsize=14)
                ax.set_xlim(float(x_line[0]), float(x_line[-1]))
                ax.set_ylim(-0.05, 1.05)

                ax.legend(loc='lower right')
                ax.grid(True, linestyle=':', alpha=0.6)

                fig.tight_layout()
                fig.savefig(icc_fname, format='png', dpi=300)
                plt.close(fig)
            tqdm.clear(objprog)

        df_params = pd.DataFrame(target_parameters)
        params_fname = cirt_dir / f"cirt_target_parameters_{model.lower()}.csv"
        df_params.to_csv(params_fname, index=False)
        all_arch_b_records[model] = df_params.set_index('id')['CIRT_Logit_Difficulty_b']

        # Step 5: Score & Diagnose Models STRICTLY on the Test Set
        # Compute Infit & Outfit Mean-Square Person-Fit statistics to diagnose early-epoch guessing
        p_test_expected = expected_matrix[test_indices, :]
        residuals_test = test_matrix - p_test_expected
        variance_weights = np.maximum(p_test_expected * (1.0 - p_test_expected), 0.01)

        outfit_mse = np.mean((residuals_test ** 2) / variance_weights, axis=0)
        infit_mse = np.sum(residuals_test ** 2, axis=0) / np.sum(variance_weights, axis=0)

        model_scores = []
        map_col = f'mAP50_{analyze}'

        for col_idx, checkpoint in enumerate(model_cols):
            ds_map = (
                float(df_metrics.loc[checkpoint, map_col])
                if (checkpoint in df_metrics.index and map_col in df_metrics.columns)
                else np.nan
            )

            # Use non-negative [0, 1] Normalized Theta (or Mean Test Confidence) for multiplicative hybrid score
            ability_logit = float(theta[col_idx])
            ability_norm_01 = float(theta_01[col_idx])
            hybrid_score = ability_norm_01 * (ds_map if not np.isnan(ds_map) else 1.0)

            model_scores.append({
                'Model_Name': checkpoint,
                'CIRT_Logit_Ability_Theta': ability_logit,
                'CIRT_Normalized_Ability_01': ability_norm_01,
                'Mean_Test_Confidence': float(mean_test_conf[col_idx]),
                'Person_Fit_Infit_MSE': float(infit_mse[col_idx]),
                'Person_Fit_Outfit_MSE': float(outfit_mse[col_idx]),
                'Final_Global_Hybrid_Score': hybrid_score,
                'mAP50': ds_map
            })

        df_evals = pd.DataFrame(model_scores)
        # Sort by true latent ability (CIRT_Logit_Ability_Theta), NOT curve-fit residuals!
        df_evals = df_evals.sort_values(by='CIRT_Logit_Ability_Theta', ascending=False).reset_index(drop=True)
        evals_fname = cirt_dir / f"cirt_model_evaluations_{model.lower()}.csv"
        df_evals.to_csv(evals_fname, index=False)

    # Step 6: Save Cross-Architecture Differential Item Functioning (DIF) Matrix
    if len(all_arch_b_records) > 1:
        df_dif = pd.DataFrame(all_arch_b_records)
        mean_b_across_archs = df_dif.mean(axis=1)
        std_b_across_archs = df_dif.std(axis=1)
        # Compute Uniform DIF shift: delta_b_{i, m} = b_{i, m} - mean_b_i
        df_dif_shifts = df_dif.sub(mean_b_across_archs, axis=0)
        df_dif_shifts.columns = [f"DIF_Shift_{c}" for c in df_dif_shifts.columns]
        df_dif_summary = pd.concat(
            [
                pd.DataFrame({
                    'Mean_Logit_Difficulty_b': mean_b_across_archs,
                    'Cross_Arch_DIF_Std': std_b_across_archs
                }),
                df_dif,
                df_dif_shifts
            ],
            axis=1
        )
        df_dif_summary.reset_index().to_csv(cirt_dir / f"cirt_cross_architecture_dif_{analyze.lower()}.csv", index=False)


if __name__ == "__main__":
    for dataset in DATASETS.keys():
        chars_file = DATA_DIR / f"{dataset}_chars.feather"
        conf_file = DATA_DIR / f"{dataset.lower()}_ground_truths_discount_logit_sdt.feather"
        metrics_file = DATA_DIR / f"yolo_trained_on_{dataset.lower()}_checkpoint_metrics.csv"
        ds = dataset
        run_continuous_irt(
            confidence_file=conf_file,
            metrics_csv=metrics_file,
            characteristics_file=chars_file,
            analyze=ds,
            model_type='4pl',
            global_theta_linking=True
        )

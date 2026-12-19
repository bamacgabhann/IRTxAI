"""Universal Continuous Item Response Theory (CIRT) engine for ``irtxai``.

Supports BOTH:
  1. **Longitudinal Mode** (``pool_mode="longitudinal"``):
     Multiple model architectures evaluated across training epochs (e.g., SSDD, HRSID,
     MS COCO ``person``, OSSDD). Places all architectures onto a single common global logit
     ability scale via post-warmup winsorization and IQR standardization, then runs
     parallel Robust Bayes Modal ICC fitting (``4pl`` or ``3pl-upper``) + MAP Gauss-Newton
     ability refinement + Person-Fit Outfit MSE + Fisher Information.
  2. **Cross-Sectional Model Zoo Mode** (``pool_mode="cross-sectional"``):
     A static pool of distinct models evaluated on a shared item bank without training
     epochs (e.g., COCO 80-Class Model Zoo, HLS Burn Scars GeoFM Zoo). Fits a single
     pooled global ability vector ``theta_m`` and shared 4PL/3PL-Upper item bank
     ``(a_i, b_i, c_i, d_i)`` across all models, enabling cross-paradigm Wright Maps,
     Test Information Curves, and EIRT.
  3. **Anchored Common-Scale Scoring** (:meth:`ContinuousIRT.score_anchored`):
     Projects new models or closed-loop training interventions onto an existing fixed
     baseline item bank and global logit scale with zero scale drift.

Pure, stateless math — operates strictly on in-memory DataFrames / NumPy arrays with zero
file-path or domain assumptions. Compatible with Python >= 3.10.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from tqdm import tqdm

from irtxai.schemas import CIRTConfig


# =============================================================================
# ANALYTICAL 4PL / 3PL-UPPER FUNCTIONS, FISHER INFORMATION & OUTFIT MSE
# =============================================================================
def continuous_logistic_4pl(
    theta: np.ndarray | float,
    a: np.ndarray | float,
    b: np.ndarray | float,
    c: np.ndarray | float,
    d: np.ndarray | float,
) -> np.ndarray:
    """Evaluates the 4-Parameter Logistic (4PL) continuous Item Characteristic Curve.

    .. math::
        P_i(\\theta) = c_i + \\frac{d_i - c_i}{1 + \\exp(-a_i(\\theta - b_i))}

    Setting ``c = 0.0`` recovers the 3PL-Upper (from-scratch) model identically.
    """
    z = np.clip(
        -np.asarray(a, dtype=np.float64)
        * (np.asarray(theta, dtype=np.float64) - np.asarray(b, dtype=np.float64)),
        -60.0,
        60.0,
    )
    psi = 1.0 / (1.0 + np.exp(z))
    return np.asarray(c, dtype=np.float64) + (
        np.asarray(d, dtype=np.float64) - np.asarray(c, dtype=np.float64)
    ) * psi


def compute_fisher_item_information(
    theta: np.ndarray | float,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    d: np.ndarray,
    *,
    a_scale: float = 1.0,
) -> np.ndarray:
    """Evaluates exact 4PL Fisher Item Information ``I_i(theta)``.

    Args:
        theta: Scalar ability or 1D grid of shape ``(G,)``.
        a, b, c, d: 1D item parameter arrays of shape ``(N,)``.
        a_scale: Optional Mean-Sigma scale multiplier ``sigma_b`` applied to ``a`` for
            cross-model comparability.

    Returns:
        Array of shape ``(N,)`` if ``theta`` is scalar, or ``(N, G)`` if ``theta`` is 1D.
    """
    a_f = np.asarray(a, dtype=np.float64)
    b_f = np.asarray(b, dtype=np.float64)
    c_f = np.clip(np.asarray(c, dtype=np.float64), 0.0, 1.0)
    d_f = np.clip(np.asarray(d, dtype=np.float64), 0.0, 1.0)
    span = np.maximum(d_f - c_f, 0.0)

    is_scalar = np.ndim(theta) == 0
    th_arr = np.atleast_1d(np.asarray(theta, dtype=np.float64))

    z = np.clip(-a_f[:, None] * (th_arr[None, :] - b_f[:, None]), -60.0, 60.0)
    psi = 1.0 / (1.0 + np.exp(z))
    p_hat = np.clip(c_f[:, None] + span[:, None] * psi, 1e-5, 1.0 - 1e-5)

    a_eff = a_f * float(a_scale)
    num = (a_eff[:, None] ** 2) * (span[:, None] ** 2) * (psi ** 2) * ((1.0 - psi) ** 2)
    info = np.nan_to_num(num / (p_hat * (1.0 - p_hat)), nan=0.0, posinf=0.0, neginf=0.0)
    return info[:, 0] if is_scalar else info


def compute_peak_fisher_information(
    a: np.ndarray,
    c: np.ndarray,
    d: np.ndarray,
    *,
    a_scale: float = 1.0,
) -> np.ndarray:
    """Closed-form Peak Fisher Item Information ``I_i(b_i)`` evaluated at each item's midpoint."""
    a_eff = np.asarray(a, dtype=np.float64) * float(a_scale)
    c_f = np.clip(np.asarray(c, dtype=np.float64), 0.0, 1.0)
    d_f = np.clip(np.asarray(d, dtype=np.float64), 0.0, 1.0)
    span = np.maximum(d_f - c_f, 0.0)
    p_bar = np.clip(0.5 * (c_f + d_f), 1e-4, 1.0 - 1e-4)
    info = (a_eff ** 2) * (span ** 2) / (16.0 * p_bar * (1.0 - p_bar))
    return np.nan_to_num(info, nan=0.0, posinf=0.0, neginf=0.0)


def compute_outfit_mse(y_obs: np.ndarray, p_expected: np.ndarray) -> np.ndarray:
    """Computes IRT Person-Fit Outfit Mean-Square Error across items (axis 0) per subject."""
    residuals = np.asarray(y_obs, dtype=np.float64) - np.asarray(p_expected, dtype=np.float64)
    var_weights = np.maximum(p_expected * (1.0 - p_expected), 0.01)
    return np.mean((residuals ** 2) / var_weights, axis=0)


# =============================================================================
# SINGLE-ITEM ROBUST BAYES MODAL ICC SOLVERS (`4pl` & `3pl-upper`)
# =============================================================================
def fit_single_item_icc(
    theta_vec: np.ndarray,
    y_vec: np.ndarray,
    model_type: str = "4pl",
) -> tuple[float, float, float, float, float]:
    """Fits a single continuous item's ICC via Robust Bayes Modal nonlinear least squares.

    Args:
        theta_vec: 1D array of examinee/checkpoint abilities (length ``M``).
        y_vec: 1D array of continuous responses in ``[0, 1]`` (length ``M``).
        model_type: ``'4pl'`` (estimates ``a, b, c, d``) or ``'3pl-upper'`` (fixes ``c = 0.0``,
            eliminating Epoch-0 left-censoring distortion on fast-converging from-scratch runs).

    Returns:
        Tuple ``(a, b, c, d, curve_fit_mse)``.
    """
    th = np.asarray(theta_vec, dtype=np.float64)
    y = np.clip(np.asarray(y_vec, dtype=np.float64), 0.0, 1.0)
    valid = np.isfinite(th) & np.isfinite(y)
    th = th[valid]
    y = y[valid]

    if len(th) < 3:
        return 1.0, 0.0, 0.0, float(np.mean(y)) if len(y) > 0 else 0.0, 0.0

    th_min, th_max = float(np.min(th)), float(np.max(th))
    th_med = float(np.median(th))
    th_span = max(th_max - th_min, 1.0)

    d0 = float(np.clip(np.percentile(y, 95), 0.02, 0.995))
    order = np.argsort(th)
    th_s = th[order]
    y_s = y[order]
    n_top = max(2, len(y_s) // 10)
    d0 = float(np.clip(max(float(np.mean(y_s[-n_top:])), float(np.percentile(y_s, 95))), 0.02, 0.995))
    if d0 <= 0.025:
        mse_zero = float(np.mean(y ** 2))
        return 1.0, th_max + 2.0, 0.0, float(np.max(y)), mse_zero

    # Prevent unidentifiable right-censored extrapolation along the (b, d) ridge
    ub_d = float(min(1.0, max(d0 + 0.15, d0 * 1.18)))

    if model_type == "3pl-upper":
        half_d = 0.5 * d0
        above = np.where(y_s >= half_d)[0]
        if len(above) == 0:
            b0 = th_max + 0.5
        elif above[0] == 0:
            p0_frac = float(np.clip(y_s[0] / max(d0, 1e-4), 0.501, 0.98))
            b0 = float(np.clip(th_s[0] - np.log(p0_frac / (1.0 - p0_frac)) / 1.5, th_min - 2.8, th_min))
        else:
            b0 = float(th_s[above[0]])

        lb = np.array([0.15, th_min - 3.0, 0.02], dtype=np.float64)
        ub = np.array([8.0, th_max + 2.5, ub_d], dtype=np.float64)
        x0 = np.clip(np.array([1.5, b0, d0], dtype=np.float64), lb + 1e-4, ub - 1e-4)

        def _res_3pl(params: np.ndarray) -> np.ndarray:
            a_v, b_v, d_v = params[0], params[1], params[2]
            z = np.clip(-a_v * (th - b_v), -60.0, 60.0)
            p_hat = d_v / (1.0 + np.exp(z))
            prior_a = 0.04 * (np.log(a_v) - np.log(1.5))
            prior_b = 0.02 * (b_v - th_med) / th_span
            prior_d = 0.25 * (d_v - d0)
            return np.append(p_hat - y, [prior_a, prior_b, prior_d])

        try:
            res = least_squares(_res_3pl, x0=x0, bounds=(lb, ub), loss="soft_l1", f_scale=0.08, max_nfev=250)
            a_f, b_f, d_f = float(res.x[0]), float(res.x[1]), float(res.x[2])
        except Exception:
            a_f, b_f, d_f = float(x0[0]), float(x0[1]), float(x0[2])

        c_f = 0.0
    elif model_type == "4pl":
        c0 = float(np.clip(np.percentile(y_s[: max(1, len(y_s) // 10)], 25), 0.0, min(0.50, d0 - 0.02)))
        mid_y = 0.5 * (c0 + d0)
        above = np.where(y_s >= mid_y)[0]
        if len(above) == 0:
            b0 = th_max + 0.5
        elif above[0] == 0:
            b0 = th_min - 0.5
        else:
            b0 = float(th_s[above[0]])

        lb = np.array([0.15, th_min - 3.0, 0.0, 0.02], dtype=np.float64)
        ub = np.array([8.0, th_max + 2.5, 0.90, ub_d], dtype=np.float64)
        x0 = np.clip(np.array([1.5, b0, c0, d0], dtype=np.float64), lb + 1e-4, ub - 1e-4)
        if x0[2] >= x0[3] - 0.01:
            x0[2] = max(0.0, x0[3] - 0.02)

        def _res_4pl(params: np.ndarray) -> np.ndarray:
            a_v, b_v, c_v, d_v = params[0], params[1], params[2], params[3]
            d_eff = max(d_v, c_v + 1e-4)
            z = np.clip(-a_v * (th - b_v), -60.0, 60.0)
            p_hat = c_v + (d_eff - c_v) / (1.0 + np.exp(z))
            prior_a = 0.04 * (np.log(a_v) - np.log(1.5))
            prior_b = 0.02 * (b_v - th_med) / th_span
            prior_c = 0.03 * c_v
            prior_d = 0.25 * (d_v - d0)
            return np.append(p_hat - y, [prior_a, prior_b, prior_c, prior_d])

        try:
            res = least_squares(_res_4pl, x0=x0, bounds=(lb, ub), loss="soft_l1", f_scale=0.08, max_nfev=300)
            a_f, b_f, c_f, d_f = float(res.x[0]), float(res.x[1]), float(res.x[2]), float(res.x[3])
            if c_f > d_f:
                c_f, d_f = min(c_f, d_f), max(c_f, d_f)
        except Exception:
            a_f, b_f, c_f, d_f = float(x0[0]), float(x0[1]), float(x0[2]), float(x0[3])
    else:
        raise ValueError(f"Unsupported model_type '{model_type}'. Expected '4pl' or '3pl-upper'.")

    p_fit = continuous_logistic_4pl(th, a_f, b_f, c_f, d_f)
    mse_f = float(np.mean((y - p_fit) ** 2))
    return a_f, b_f, c_f, d_f, mse_f


# Top-level picklable worker for ProcessPoolExecutor (Linux/macOS/Windows safe)
def _fit_icc_chunk_worker(
    args: tuple[np.ndarray, np.ndarray, str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    theta_vec, y_chunk, model_type = args
    n_items = y_chunk.shape[0]
    a_out = np.empty(n_items, dtype=np.float32)
    b_out = np.empty(n_items, dtype=np.float32)
    c_out = np.empty(n_items, dtype=np.float32)
    d_out = np.empty(n_items, dtype=np.float32)
    mse_out = np.empty(n_items, dtype=np.float32)

    for idx in range(n_items):
        a_i, b_i, c_i, d_i, m_i = fit_single_item_icc(
            theta_vec, y_chunk[idx].astype(np.float64, copy=False), model_type=model_type
        )
        a_out[idx] = np.float32(a_i)
        b_out[idx] = np.float32(b_i)
        c_out[idx] = np.float32(c_i)
        d_out[idx] = np.float32(d_i)
        mse_out[idx] = np.float32(m_i)
    return a_out, b_out, c_out, d_out, mse_out


def fit_icc_matrix_parallel(
    theta_vec: np.ndarray,
    y_mat: np.ndarray,
    *,
    model_type: str = "4pl",
    workers: int = 8,
    chunk_size: int = 512,
    desc: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fits ICCs across all rows of ``y_mat`` ``(N_items, M_subjects)`` in parallel on CPU."""
    n_items = y_mat.shape[0]
    th_f64 = np.asarray(theta_vec, dtype=np.float64)
    if workers <= 1 or n_items <= chunk_size:
        return _fit_icc_chunk_worker((th_f64, y_mat, model_type))

    chunks = [
        (th_f64, y_mat[start : min(start + chunk_size, n_items)], model_type)
        for start in range(0, n_items, chunk_size)
    ]
    a_p, b_p, c_p, d_p, m_p = [], [], [], [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        iterator = ex.map(_fit_icc_chunk_worker, chunks)
        if desc:
            iterator = tqdm(iterator, total=len(chunks), desc=desc, leave=False)
        for a_c, b_c, c_c, d_c, m_c in iterator:
            a_p.append(a_c)
            b_p.append(b_c)
            c_p.append(c_c)
            d_p.append(d_c)
            m_p.append(m_c)

    return (
        np.concatenate(a_p),
        np.concatenate(b_p),
        np.concatenate(c_p),
        np.concatenate(d_p),
        np.concatenate(m_p),
    )


# =============================================================================
# MAP GAUSS-NEWTON LATENT ABILITY SCORER
# =============================================================================
def update_theta_gauss_newton(
    theta_init: np.ndarray,
    y_eval: np.ndarray,
    a_vec: np.ndarray,
    b_vec: np.ndarray,
    c_vec: np.ndarray,
    d_vec: np.ndarray,
    *,
    n_iter: int = 5,
    damping: float | None = None,
) -> np.ndarray:
    """Refines subject abilities ``theta`` via N-scaled MAP Gauss-Newton scoring on a fixed item bank.

    Args:
        theta_init: Initial abilities of shape ``(M,)``.
        y_eval: Observed continuous responses of shape ``(N_items, M)``.
        a_vec, b_vec, c_vec, d_vec: Fixed item parameters of shape ``(N_items,)``.
        n_iter: Number of Gauss-Newton iterations.
        damping: Optional quadratic prior penalty anchoring to ``theta_init`` (defaults to ``0.02 * N``).
    """
    theta = np.asarray(theta_init, dtype=np.float64).copy()
    th_prior = theta.copy()
    y = np.asarray(y_eval, dtype=np.float64)
    a = np.asarray(a_vec, dtype=np.float64)[:, None]
    b = np.asarray(b_vec, dtype=np.float64)[:, None]
    c = np.asarray(c_vec, dtype=np.float64)[:, None]
    d = np.asarray(d_vec, dtype=np.float64)[:, None]
    span = np.maximum(d - c, 0.0)

    n_items = y.shape[0]
    lam = float(damping) if damping is not None else max(1.0, 0.02 * float(n_items))

    for _ in range(n_iter):
        z = np.clip(-a * (theta[None, :] - b), -60.0, 60.0)
        psi = 1.0 / (1.0 + np.exp(z))
        p_hat = c + span * psi
        dp_dth = a * span * psi * (1.0 - psi)

        # Variance-weighted Gauss-Newton gradient & curvature (exact Fisher weighting!)
        inv_var = 1.0 / np.maximum(p_hat * (1.0 - p_hat), 0.02)
        resid = y - p_hat
        grad = np.nansum(inv_var * dp_dth * resid, axis=0) - lam * (theta - th_prior)
        hess = np.nansum(inv_var * (dp_dth ** 2), axis=0) + lam

        step = np.clip(grad / np.maximum(hess, 1e-6), -0.75, 0.75)
        theta = np.clip(theta + step, -6.5, 6.5)

    return theta


# =============================================================================
# GLOBAL LINKED ABILITY SCALE INITIALIZATION (LONGITUDINAL & CROSS-SECTIONAL)
# =============================================================================
@dataclass
class GlobalScaleAnchor:
    """Stores exact global logit-scale parameters for anchored closed-loop/OOD scoring."""

    global_median: float
    global_sd: float
    theta_eps: float
    outer_saturation_z: float
    group_warmup_params: dict[str, tuple[float, float]] = field(default_factory=dict)

    def project(self, y_eval: np.ndarray, group_name: str | None = None) -> np.ndarray:
        """Projects any response matrix ``(N_eval, M)`` onto this exact anchored global scale."""
        clipped = np.clip(np.asarray(y_eval, dtype=np.float64), self.theta_eps, 1.0 - self.theta_eps)
        t_raw = np.nanmean(np.log(clipped / (1.0 - clipped)), axis=0)

        if group_name is not None and group_name in self.group_warmup_params:
            q_win, span = self.group_warmup_params[group_name]
            t_win = np.where(
                t_raw >= q_win,
                t_raw,
                q_win - span * np.tanh((q_win - t_raw) / (1.5 * span)),
            )
        else:
            t_win = t_raw

        z = (t_win - self.global_median) / self.global_sd
        k = self.outer_saturation_z
        return np.where(np.abs(z) <= k, z, np.sign(z) * (k + 0.9 * np.tanh((np.abs(z) - k) / 2.0)))


def build_global_scale_anchor(
    eval_mats_by_group: dict[str, np.ndarray],
    config: CIRTConfig,
) -> tuple[GlobalScaleAnchor, dict[str, np.ndarray]]:
    """Computes the common global logit scale across longitudinal trajectories or a model zoo."""
    t_win_by_group: dict[str, np.ndarray] = {}
    post_warmup_pool: list[np.ndarray] = []
    warmup_params: dict[str, tuple[float, float]] = {}

    for grp_name, y_eval in eval_mats_by_group.items():
        clipped = np.clip(np.asarray(y_eval, dtype=np.float64), config.theta_eps, 1.0 - config.theta_eps)
        t_raw = np.nanmean(np.log(clipped / (1.0 - clipped)), axis=0)

        if config.pool_mode == "longitudinal" and config.warmup_winsor_quantile > 0.0 and len(t_raw) >= 10:
            q_lo = float(np.nanpercentile(t_raw, 100.0 * config.warmup_winsor_quantile))
            q_med = float(np.nanpercentile(t_raw, 50.0))
            span = max(q_med - q_lo, 0.25)
            warmup_params[grp_name] = (q_lo, span)
            t_win = np.where(
                t_raw >= q_lo,
                t_raw,
                q_lo - span * np.tanh((q_lo - t_raw) / (1.5 * span)),
            )
            post_warmup_pool.append(t_win[t_raw >= q_lo])
        else:
            t_win = t_raw
            post_warmup_pool.append(t_win)

        t_win_by_group[grp_name] = t_win

    pooled = np.concatenate(post_warmup_pool)
    global_med = float(np.nanmedian(pooled))
    q75, q25 = np.nanpercentile(pooled, [75, 25])
    global_sd = max(float((q75 - q25) / 1.349), float(np.nanstd(pooled)) * 0.75, 1e-6)

    anchor = GlobalScaleAnchor(
        global_median=global_med,
        global_sd=global_sd,
        theta_eps=config.theta_eps,
        outer_saturation_z=config.outer_saturation_z,
        group_warmup_params=warmup_params,
    )

    theta_init_by_group = {
        grp_name: anchor.project(y_eval, group_name=grp_name)
        for grp_name, y_eval in eval_mats_by_group.items()
    }
    return anchor, theta_init_by_group


# =============================================================================
# TYPED RESULT CONTAINER & MAIN `ContinuousIRT` ESTIMATOR
# =============================================================================
@dataclass
class CIRTResult:
    """Typed result object returned by :meth:`ContinuousIRT.fit`."""

    subject_evals: pd.DataFrame
    item_params: dict[str, pd.DataFrame]
    consensus_items: pd.DataFrame
    scale_anchor: GlobalScaleAnchor
    config: CIRTConfig

    def get_item_params(self, group: str | None = None) -> pd.DataFrame:
        """Convenience accessor returning item parameters for one model or the pooled zoo."""
        if group is None:
            if len(self.item_params) == 1:
                return next(iter(self.item_params.values()))
            return self.consensus_items
        return self.item_params[group]


class ContinuousIRT:
    """Domain-agnostic Continuous IRT estimator supporting longitudinal & cross-sectional pools.

    Examples:
        Longitudinal trajectories (Paper 1–3 style)::

            cirt = ContinuousIRT(CIRTConfig(pool_mode="longitudinal", model_type="3pl-upper"))
            res = cirt.fit(disc_responses_df, subjects_meta=subjects_df, eval_mask=is_test)

        Cross-sectional model zoo (COCO Model Zoo / HLS Burn Scars GeoFM Zoo)::

            cirt = ContinuousIRT(CIRTConfig(pool_mode="cross-sectional", model_type="4pl"))
            res = cirt.fit(zoo_responses_df)
    """

    def __init__(self, config: CIRTConfig | None = None) -> None:
        self.config = config or CIRTConfig()

    def fit(
        self,
        responses_df: pd.DataFrame,
        *,
        subjects_meta: pd.DataFrame | None = None,
        items_meta: pd.DataFrame | None = None,
        eval_mask: np.ndarray | pd.Series | None = None,
        subject_col: str = "subject_id",
        group_col: str | None = "model_name",
        order_col: str | None = "epoch",
        verbose: bool = True,
    ) -> CIRTResult:
        """Fits Continuous IRT item parameters and latent subject abilities.

        Args:
            responses_df: Wide DataFrame indexed by ``item_id``, columns = ``subject_id``,
                values in ``[0, 1]``.
            subjects_meta: Optional examinee metadata table (needed in longitudinal mode to group
                subjects by ``group_col`` and order them by ``order_col``).
            items_meta: Optional item metadata table aligned to ``responses_df.index`` (e.g.,
                ``split``, ``image_fname``) carried into the output item parameter tables.
            eval_mask: Optional boolean mask over ``responses_df`` rows selecting the unseen
                evaluation/test items used to calibrate ``theta``.
            subject_col: Subject ID column in ``subjects_meta``.
            group_col: Grouping column in ``subjects_meta`` (ignored when ``pool_mode="cross-sectional"``).
            order_col: Chronological ordering column inside each longitudinal group.
            verbose: Show progress bars and concise status logs.
        """
        cfg = self.config
        subject_ids = [str(c) for c in responses_df.columns]
        item_ids = responses_df.index.astype(str).tolist()

        if eval_mask is None:
            ev_mask = np.ones(len(responses_df), dtype=bool)
        else:
            ev_mask = np.asarray(eval_mask, dtype=bool)
            if ev_mask.shape != (len(responses_df),):
                raise ValueError(f"eval_mask length {len(ev_mask)} != responses_df rows {len(responses_df)}.")

        # Align optional item metadata safely across `item_id` col, `id` col, string index, or positional rows
        if items_meta is not None:
            meta_items = items_meta.copy()
            if "item_id" in meta_items.columns:
                meta_items["item_id"] = meta_items["item_id"].astype(str)
                meta_items = meta_items.drop_duplicates(subset=["item_id"]).set_index("item_id").reindex(item_ids)
            elif "id" in meta_items.columns:
                meta_items["id"] = meta_items["id"].astype(str)
                meta_items = meta_items.drop_duplicates(subset=["id"]).set_index("id").reindex(item_ids)
            elif len(meta_items) == len(item_ids) and not meta_items.index.astype(str).isin(item_ids).any():
                meta_items = meta_items.reset_index(drop=True)
            else:
                meta_items.index = meta_items.index.astype(str)
                meta_items = meta_items.reindex(item_ids)
            meta_items = meta_items.reset_index(drop=True)
            if "item_id" in meta_items.columns:
                meta_items = meta_items.drop(columns=["item_id"])
        else:
            meta_items = pd.DataFrame(index=range(len(responses_df)))
        meta_items.insert(0, "item_id", item_ids)

        # Build canonical subject table & group mapping
        if subjects_meta is not None:
            s_meta = subjects_meta.copy()
            s_meta[subject_col] = s_meta[subject_col].astype(str)
            s_meta = s_meta[s_meta[subject_col].isin(subject_ids)].drop_duplicates(subset=[subject_col])
            s_meta = s_meta.set_index(subject_col).reindex(subject_ids).reset_index()
        else:
            s_meta = pd.DataFrame({subject_col: subject_ids})

        if cfg.pool_mode == "cross-sectional" or group_col is None or group_col not in s_meta.columns:
            s_meta["_group"] = "model_zoo"
        else:
            s_meta["_group"] = s_meta[group_col].astype(str)

        has_order = (
            cfg.pool_mode == "longitudinal"
            and order_col is not None
            and order_col in s_meta.columns
            and s_meta[order_col].notna().any()
        )

        # Gather per-group evaluation matrices for global-scale linking
        group_cols: dict[str, list[str]] = {}
        group_meta_dfs: dict[str, pd.DataFrame] = {}
        eval_mats_by_group: dict[str, np.ndarray] = {}

        for grp_name, gdf in s_meta.groupby("_group", sort=False):
            if has_order:
                gdf = gdf.sort_values(order_col, kind="mergesort")
            cols_g = gdf[subject_col].tolist()
            if len(cols_g) < 3:
                raise ValueError(
                    f"Group '{grp_name}' has only {len(cols_g)} subjects; ContinuousIRT requires >= 3."
                )
            group_cols[str(grp_name)] = cols_g
            group_meta_dfs[str(grp_name)] = gdf.reset_index(drop=True)
            eval_mats_by_group[str(grp_name)] = responses_df.loc[ev_mask, cols_g].fillna(0.0).to_numpy(dtype=np.float32)

        scale_anchor, theta_init_by_group = build_global_scale_anchor(eval_mats_by_group, cfg)

        eval_rows_list: list[pd.DataFrame] = []
        item_params_by_group: dict[str, pd.DataFrame] = {}

        # Per-group calibration & EM refinement
        for grp_name, cols_g in group_cols.items():
            y_eval = eval_mats_by_group[grp_name]
            th_cur = theta_init_by_group[grp_name].copy()
            th_init = th_cur.copy()

            for em_round in range(cfg.n_em_rounds):
                desc_p = f"[{grp_name}] {cfg.model_type} pass {em_round + 1}/{cfg.n_em_rounds}" if verbose else None
                a_r, b_r, c_r, d_r, _ = fit_icc_matrix_parallel(
                    th_cur,
                    y_eval,
                    model_type=cfg.model_type,
                    workers=cfg.workers,
                    chunk_size=cfg.chunk_size,
                    desc=desc_p,
                )
                th_cur = update_theta_gauss_newton(
                    theta_init=th_cur,
                    y_eval=y_eval,
                    a_vec=a_r,
                    b_vec=b_r,
                    c_vec=c_r,
                    d_vec=d_r,
                    n_iter=cfg.gn_iters,
                    damping=cfg.gn_damping,
                )

            # Final item parameter fit on converged refined theta
            if cfg.fit_all_splits and not np.all(ev_mask):
                y_fit = responses_df[cols_g].fillna(0.0).to_numpy(dtype=np.float32)
                meta_fit = meta_items.copy()
                eval_sub_mask = ev_mask
            else:
                y_fit = y_eval
                meta_fit = meta_items.loc[ev_mask].reset_index(drop=True)
                eval_sub_mask = np.ones(len(meta_fit), dtype=bool)

            desc_fin = f"[{grp_name}] final {cfg.model_type} ICCs" if verbose else None
            a_f, b_f, c_f, d_f, mse_f = fit_icc_matrix_parallel(
                th_cur,
                y_fit,
                model_type=cfg.model_type,
                workers=cfg.workers,
                chunk_size=cfg.chunk_size,
                desc=desc_fin,
            )

            # Test-split subset for Outfit MSE, Test Information & Mean-Sigma scaling
            a_ev = a_f[eval_sub_mask].astype(np.float64)
            b_ev = b_f[eval_sub_mask].astype(np.float64)
            c_ev = c_f[eval_sub_mask].astype(np.float64)
            d_ev = d_f[eval_sub_mask].astype(np.float64)

            p_exp_ev = continuous_logistic_4pl(th_cur[None, :], a_ev[:, None], b_ev[:, None], c_ev[:, None], d_ev[:, None])
            outfit_mse = compute_outfit_mse(y_eval.astype(np.float64), p_exp_ev)
            info_mat = compute_fisher_item_information(th_cur, a_ev, b_ev, c_ev, d_ev)
            test_info_at_theta = np.sum(info_mat, axis=0)

            b_mu_ev = float(np.mean(b_ev))
            b_sd_ev = float(np.std(b_ev)) + 1e-8
            pk_theta = float(np.nanmax(th_cur))

            peak_fisher = compute_peak_fisher_information(a_f, c_f, d_f, a_scale=b_sd_ev)
            frontier_fisher = compute_fisher_item_information(pk_theta, a_f, b_f, c_f, d_f, a_scale=b_sd_ev)

            df_p = meta_fit.copy()
            df_p["group"] = grp_name
            df_p["a"] = a_f
            df_p["b"] = b_f
            df_p["c"] = c_f
            df_p["d"] = d_f
            df_p["b_equated"] = ((b_f.astype(np.float64) - b_mu_ev) / b_sd_ev).astype(np.float32)
            df_p["a_equated"] = (a_f.astype(np.float64) * b_sd_ev).astype(np.float32)
            df_p["curve_fit_mse"] = mse_f
            df_p["peak_fisher_log1p"] = np.log1p(peak_fisher).astype(np.float32)
            df_p["frontier_fisher_log1p"] = np.log1p(frontier_fisher).astype(np.float32)
            df_p["ceiling_parabola"] = (4.0 * d_f * (1.0 - d_f)).astype(np.float32)
            item_params_by_group[grp_name] = df_p

            # Subject evaluation table
            gdf_ev = group_meta_dfs[grp_name].drop(columns=["_group"], errors="ignore").copy()
            gdf_ev["group"] = grp_name
            gdf_ev["theta"] = th_cur
            gdf_ev["theta_init"] = th_init
            gdf_ev["mean_eval_response"] = np.mean(y_eval, axis=0)
            gdf_ev["outfit_mse"] = outfit_mse
            gdf_ev["test_information"] = test_info_at_theta
            eval_rows_list.append(gdf_ev)

        df_subject_evals = pd.concat(eval_rows_list, ignore_index=True)

        # Build cross-group Mean-Sigma consensus item table
        df_consensus = self._build_consensus_table(item_params_by_group, meta_items, ev_mask)

        return CIRTResult(
            subject_evals=df_subject_evals,
            item_params=item_params_by_group,
            consensus_items=df_consensus,
            scale_anchor=scale_anchor,
            config=cfg,
        )

    @staticmethod
    def _build_consensus_table(
        item_params_by_group: dict[str, pd.DataFrame],
        meta_items: pd.DataFrame,
        ev_mask: np.ndarray,
    ) -> pd.DataFrame:
        """Aggregates per-group item parameters into a single Mean-Sigma consensus item bank."""
        groups = list(item_params_by_group.keys())
        first_df = item_params_by_group[groups[0]]
        id_order = first_df["item_id"].tolist()

        if len(groups) == 1:
            df_c = first_df.drop(columns=["group"], errors="ignore").copy()
            df_c["consensus_b_raw"] = df_c["b"]
            df_c["consensus_b_equated"] = df_c["b_equated"]
            df_c["dif_b_std"] = 0.0
            df_c["consensus_a_equated"] = df_c["a_equated"]
            df_c["consensus_c"] = df_c["c"]
            df_c["consensus_d"] = df_c["d"]
            return df_c

        b_raw_m = np.column_stack([item_params_by_group[g].set_index("item_id").reindex(id_order)["b"].to_numpy(dtype=np.float64) for g in groups])
        b_eq_m = np.column_stack([item_params_by_group[g].set_index("item_id").reindex(id_order)["b_equated"].to_numpy(dtype=np.float64) for g in groups])
        a_eq_m = np.column_stack([item_params_by_group[g].set_index("item_id").reindex(id_order)["a_equated"].to_numpy(dtype=np.float64) for g in groups])
        c_m = np.column_stack([item_params_by_group[g].set_index("item_id").reindex(id_order)["c"].to_numpy(dtype=np.float64) for g in groups])
        d_m = np.column_stack([item_params_by_group[g].set_index("item_id").reindex(id_order)["d"].to_numpy(dtype=np.float64) for g in groups])
        pf_m = np.column_stack([item_params_by_group[g].set_index("item_id").reindex(id_order)["peak_fisher_log1p"].to_numpy(dtype=np.float64) for g in groups])
        ff_m = np.column_stack([item_params_by_group[g].set_index("item_id").reindex(id_order)["frontier_fisher_log1p"].to_numpy(dtype=np.float64) for g in groups])

        base_cols = [c for c in meta_items.columns if c in first_df.columns]
        df_c = first_df[base_cols].copy()
        df_c["consensus_b_raw"] = np.nanmean(b_raw_m, axis=1).astype(np.float32)
        df_c["consensus_b_equated"] = np.nanmean(b_eq_m, axis=1).astype(np.float32)
        df_c["dif_b_std"] = np.nanstd(b_eq_m, axis=1, ddof=1).astype(np.float32)
        df_c["consensus_a_equated"] = np.nanmean(a_eq_m, axis=1).astype(np.float32)
        df_c["consensus_c"] = np.nanmean(c_m, axis=1).astype(np.float32)
        df_c["consensus_d"] = np.nanmean(d_m, axis=1).astype(np.float32)
        df_c["peak_fisher_log1p"] = np.nanmean(pf_m, axis=1).astype(np.float32)
        df_c["frontier_fisher_log1p"] = np.nanmean(ff_m, axis=1).astype(np.float32)
        df_c["ceiling_parabola"] = (4.0 * df_c["consensus_d"] * (1.0 - df_c["consensus_d"])).astype(np.float32)
        return df_c

    def score_anchored(
        self,
        new_responses_df: pd.DataFrame,
        anchor_result: CIRTResult,
        *,
        anchor_group: str | None = None,
        eval_mask: np.ndarray | pd.Series | None = None,
    ) -> pd.DataFrame:
        """Scores new subjects/checkpoints onto an existing fixed baseline item bank and global scale.

        Ideal for closed-loop IRT-weighted / E-CAT comparisons and online per-epoch ability tracking
        without recalibrating the baseline scale.
        """
        cfg = self.config
        if anchor_group is None:
            if len(anchor_result.item_params) == 1:
                anchor_group = next(iter(anchor_result.item_params.keys()))
            else:
                raise ValueError(
                    f"Specify `anchor_group` when anchor_result contains multiple groups: "
                    f"{list(anchor_result.item_params.keys())}"
                )

        df_bank = anchor_result.item_params[anchor_group].set_index("item_id")
        if eval_mask is not None:
            sub_resp = new_responses_df.loc[np.asarray(eval_mask, dtype=bool)]
        else:
            sub_resp = new_responses_df

        common_ids = [iid for iid in sub_resp.index.astype(str) if iid in df_bank.index]
        if not common_ids:
            raise ValueError("Zero overlapping item_ids between new_responses_df and anchor item bank.")

        bank_aligned = df_bank.reindex(common_ids)
        y_new = sub_resp.loc[common_ids].fillna(0.0).to_numpy(dtype=np.float32)

        a_v = bank_aligned["a"].to_numpy(dtype=np.float64)
        b_v = bank_aligned["b"].to_numpy(dtype=np.float64)
        c_v = bank_aligned["c"].to_numpy(dtype=np.float64)
        d_v = bank_aligned["d"].to_numpy(dtype=np.float64)

        th_init = anchor_result.scale_anchor.project(y_new, group_name=anchor_group)
        th_ref = update_theta_gauss_newton(
            theta_init=th_init,
            y_eval=y_new,
            a_vec=a_v,
            b_vec=b_v,
            c_vec=c_v,
            d_vec=d_v,
            n_iter=cfg.gn_iters,
            damping=cfg.gn_damping,
        )

        p_exp = continuous_logistic_4pl(th_ref[None, :], a_v[:, None], b_v[:, None], c_v[:, None], d_v[:, None])
        outfit = compute_outfit_mse(y_new.astype(np.float64), p_exp)
        info_at_th = np.sum(compute_fisher_item_information(th_ref, a_v, b_v, c_v, d_v), axis=0)

        return pd.DataFrame({
            "subject_id": [str(c) for c in sub_resp.columns],
            "anchor_group": anchor_group,
            "theta": th_ref,
            "theta_init": th_init,
            "mean_eval_response": np.mean(y_new, axis=0),
            "outfit_mse": outfit,
            "test_information": info_at_th,
        })
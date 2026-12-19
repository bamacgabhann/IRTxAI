"""Continuous Multidimensional Item Response Theory (MIRT) Engine for ``irtxai``.

Implements vectorized Alternating Bayes-Modal (MAP) Continuous MIRT in pure NumPy/SciPy
(zero PyTorch or binary-quadrature dependency), supporting two complementary psychometric
architectures over continuous probability matrices :math:`Y \\in [0, 1]^{N \\times M}`:

  1. **Exploratory Continuous MIRT (``mode="exploratory"``):**
     .. math::
         \\hat{P}_{i,m} = c_i + (d_i - c_i)\\,\\sigma\\!\\left(\\mathbf{a}_i^\\top \\boldsymbol{\\theta}_m + \\delta_i\\right)

     Enforces exact centering (:math:`\\bar{\\boldsymbol{\\theta}} = \\mathbf{0}`) and
     whitening (:math:`\\operatorname{Cov}(\\boldsymbol{\\Theta}) = \\mathbf{I}_K`), supports
     ``general_first`` (Dimension 1 = General Ability, Dimensions 2..K = Kaiser Varimax)
     and full ``varimax`` rotations, and computes Mark Reckase's multidimensional item
     geometry (``mdisc``, ``mdiff``, and directional cosines ``cos_alpha_1 .. cos_alpha_K``)
     for direct integration with :class:`irtxai.eirt.ExplanatoryIRT`.

  2. **Confirmatory Bifactor Continuous MIRT (``mode="bifactor"``):**
     .. math::
         \\hat{P}_{i,m} = c_i + (d_i - c_i)\\,\\sigma\\!\\left(
             a_{i,G}\\,\\theta_{m,G} + a_{i,S}\\,\\theta_{m,S_{g(i)}} + \\delta_i
         \\right)

     Each item loads strictly on one shared General factor (:math:`a_{i,G} \\ge 0`) and one
     known Specific group factor :math:`g(i)` (e.g., COCO's 12 ``supercategories`` or
     tri-continental wildfire biomes), with specific abilities projected orthogonal to
     :math:`\\theta_G`. Reports global and per-group **Explained Common Variance (ECV)**.

Also provides :meth:`MultidimensionalIRT.score_subjects` for anchored zero-shot OOD
ability scoring (e.g., scoring CONUS-trained models on CEMS-HLS Europe or Boreal Alaska)
and publication visualization helpers (:func:`plot_mirt_capability_map`,
:func:`plot_bifactor_ecv_and_profiles`).

Compatible with Python >= 3.10.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field


# =============================================================================
# 1. VALIDATED PYDANTIC V2 CONFIGURATION & RESULT CONTAINER
# =============================================================================
class MIRTConfig(BaseModel):
    """Validated configuration for :class:`MultidimensionalIRT`."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["exploratory", "bifactor"] = Field(
        default="exploratory",
        description="MIRT structure: 'exploratory' (K dense factors + rotation) or 'bifactor' (General + Specific groups).",
    )
    n_dims: int = Field(
        default=2,
        ge=1,
        le=8,
        description="Number of latent dimensions K for exploratory mode (ignored in bifactor mode, where K = 1 + n_groups).",
    )
    model_type: Literal["3pl-upper", "4pl", "2pl"] = Field(
        default="3pl-upper",
        description="Item response asymptote family: '3pl-upper' (c=0, d free), '4pl' (c,d free), or '2pl' (c=0, d=1).",
    )
    rotation: Literal["general_first", "varimax", "principal", "none"] = Field(
        default="general_first",
        description=(
            "Post-convergence orthogonal rotation for exploratory mode: "
            "'general_first' (Dim 1 = General Ability, Dims 2..K = Varimax), "
            "'varimax' (full K-D Varimax), 'principal' (SVD principal axes), or 'none'."
        ),
    )
    huber_delta: float = Field(
        default=0.10,
        gt=1e-4,
        description="Pseudo-Huber transition scale kappa (controls outlier robustness, analogous to soft_l1 f_scale).",
    )
    a_max: float = Field(default=6.0, gt=0.5, description="Upper magnitude bound on item discrimination loadings.")
    delta_bound: float = Field(default=12.0, gt=1.0, description="Symmetric bound on item intercepts delta_i.")
    theta_bound: float = Field(default=5.0, gt=1.0, description="Symmetric bound on subject latent coordinates.")
    prior_theta: float = Field(default=0.005, ge=0.0, description="Base Gaussian MAP prior weight on subject abilities.")
    prior_a: float = Field(default=0.0025, ge=0.0, description="Base Gaussian MAP prior weight on item discriminations.")
    prior_delta: float = Field(default=0.0005, ge=0.0, description="Weak Gaussian MAP prior weight on item intercepts.")
    prior_d: float = Field(default=0.06, ge=0.0, description="Bayes-modal ceiling anchor weight preventing right-censored drift.")
    prior_c: float = Field(default=0.002, ge=0.0, description="Weak zero-centered prior on 4PL lower floor c_i.")
    max_iter: int = Field(default=50, ge=5, le=300, description="Maximum alternating Gauss-Newton MAP iterations.")
    tol: float = Field(default=5e-5, gt=0.0, description="Relative objective convergence tolerance.")
    damping_init: float = Field(default=1e-3, gt=0.0, description="Levenberg-Marquardt diagonal damping floor.")
    var_floor: float = Field(default=0.01, gt=0.0, description="Variance floor for Person-Fit Outfit MSE.")
    random_state: int = Field(default=42, description="Deterministic seed for tie-breaking.")


@dataclass
class MIRTResult:
    """Typed output container returned by :meth:`MultidimensionalIRT.fit`."""

    mode: str
    n_dims: int
    dim_names: list[str]
    item_params: pd.DataFrame
    subject_abilities: pd.DataFrame
    fit_summary: dict[str, float]
    history: pd.DataFrame
    config: MIRTConfig
    bifactor_summary: pd.DataFrame | None = None
    ecv: float | None = None
    group_names: list[str] = field(default_factory=list)

    def to_markdown(self, out_path: str | Path | None = None) -> str:
        """Generates a publication-ready Markdown summary of the fitted MIRT model."""
        fs = self.fit_summary
        lines: list[str] = [
            f"# Continuous MIRT Report (`mode={self.mode}`, `model_type={self.config.model_type}`, $K={self.n_dims}$)",
            (
                f"*Items: $N = {int(fs['n_items']):,}$ | Subjects: $M = {int(fs['n_subjects']):,}$ | "
                f"RMSE = `{fs['rmse']:.4f}` | $R^2$ = `{fs['r2']:.4f}` | "
                f"Mean Outfit MSE = `{fs['mean_outfit_mse']:.4f}` | "
                f"Converged in {int(fs['n_iters'])} iters*"
            ),
            "",
        ]
        if self.ecv is not None:
            lines.append(f"**Global Explained Common Variance (ECV):** `{self.ecv:.4f}` ({100.0 * self.ecv:.1f}% general variance)")
            lines.append("")

        lines.extend([
            "## 1. Item Parameter & Reckase Geometry Summary",
            self._item_summary_table().to_markdown(index=False),
            "",
        ])

        if self.bifactor_summary is not None and not self.bifactor_summary.empty:
            lines.extend([
                "## 2. Bifactor Group Decomposition & Per-Group ECV",
                self.bifactor_summary.to_markdown(index=False),
                "",
            ])

        # Subject abilities preview (aggregate by group if longitudinal with many rows)
        lines.append("## 3. Subject / Model Latent Ability Coordinates")
        if len(self.subject_abilities) <= 45:
            lines.append(self.subject_abilities.round(4).to_markdown(index=False))
        else:
            lines.append(f"*(Showing top 20 and bottom 10 of {len(self.subject_abilities):,} subjects sorted by `{self.dim_names[0]}`)*")
            s_sorted = self.subject_abilities.sort_values(self.dim_names[0], ascending=False)
            lines.append(pd.concat([s_sorted.head(20), s_sorted.tail(10)]).round(4).to_markdown(index=False))
        lines.append("")

        text = "\n".join(lines)
        if out_path is not None:
            p = Path(out_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text, encoding="utf-8")
        return text

    def _item_summary_table(self) -> pd.DataFrame:
        cols = ["mdisc", "mdiff", "delta", "c", "d", "item_mse"] + [
            c for c in self.item_params.columns if c.startswith("cos_alpha_") or c in ("a_general", "a_specific")
        ]
        rows = []
        for c in cols:
            if c not in self.item_params.columns:
                continue
            s = pd.to_numeric(self.item_params[c], errors="coerce").dropna()
            if s.empty:
                continue
            rows.append({
                "parameter": c,
                "mean": round(float(s.mean()), 4),
                "std": round(float(s.std()), 4),
                "p10": round(float(s.quantile(0.10)), 4),
                "median": round(float(s.median()), 4),
                "p90": round(float(s.quantile(0.90)), 4),
            })
        return pd.DataFrame(rows)

    def save(self, out_dir: str | Path) -> Path:
        """Persists item parameters, subject abilities, convergence history, and Markdown report."""
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        self.item_params.to_parquet(d / "mirt_item_params.parquet", index=False)
        self.subject_abilities.to_csv(d / "mirt_subject_abilities.csv", index=False)
        self.history.to_csv(d / "mirt_convergence_history.csv", index=False)
        pd.DataFrame([self.fit_summary]).to_csv(d / "mirt_fit_summary.csv", index=False)
        if self.bifactor_summary is not None:
            self.bifactor_summary.to_csv(d / "mirt_bifactor_group_summary.csv", index=False)
        md_path = d / "mirt_report.md"
        self.to_markdown(md_path)
        return md_path


# =============================================================================
# 2. LOW-LEVEL MATH: SIGMOID, PSEUDO-HUBER, VARIMAX & RECKASE GEOMETRY
# =============================================================================
def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -45.0, 45.0)))


def _pseudo_huber_loss_and_weights(
    residual: np.ndarray,
    kappa: float,
) -> tuple[float, np.ndarray]:
    """Computes Pseudo-Huber loss sum and IRLS weights ``w = 1 / sqrt(1 + (r/kappa)^2)``."""
    scaled = residual / kappa
    inv_sqrt = 1.0 / np.sqrt(1.0 + scaled * scaled)
    loss = float((kappa * kappa) * np.sum((1.0 / inv_sqrt) - 1.0))
    return loss, inv_sqrt


def _kaiser_varimax_rotation(
    loadings: np.ndarray,
    *,
    max_iter: int = 100,
    tol: float = 1e-7,
    normalize_rows: bool = True,
) -> np.ndarray:
    """Computes the exact orthogonal Kaiser Varimax rotation matrix ``R`` (``R^T R = I``)."""
    n_rows, k = loadings.shape
    if k <= 1:
        return np.eye(k, dtype=np.float64)

    if normalize_rows:
        # Floored row normalization prevents near-zero noise items from distorting the rotation
        norms = np.maximum(np.linalg.norm(loadings, axis=1, keepdims=True), 0.25)
        L = loadings / norms
    else:
        L = loadings.astype(np.float64, copy=True)

    R = np.eye(k, dtype=np.float64)
    d_old = 0.0
    for _ in range(max_iter):
        B = L @ R
        col_mean_sq = np.mean(B * B, axis=0, keepdims=True)
        M = L.T @ (B * B * B - B * col_mean_sq)
        u, s, vt = np.linalg.svd(M, full_matrices=False)
        R = u @ vt
        d_new = float(np.sum(s))
        if d_old > 0.0 and abs(d_new - d_old) / max(d_new, 1e-12) < tol:
            break
        d_old = d_new
    return R


def _whiten_and_absorb(
    theta: np.ndarray,
    a_mat: np.ndarray,
    delta: np.ndarray,
    mean_resp_by_subj: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Centers and whitens ``theta`` to mean 0 and covariance ``I_K``, preserving ``A @ Theta^T + delta``."""
    m_subjs, k_dims = theta.shape
    mu = np.mean(theta, axis=0)
    theta_c = theta - mu[None, :]
    delta_new = delta + a_mat @ mu

    cov = (theta_c.T @ theta_c) / float(max(m_subjs, 1))
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, 1e-4)

    # Symmetric whitening matrix W = Q Lambda^{-1/2} Q^T and inverse W^{-1} = Q Lambda^{1/2} Q^T
    w_mat = (eigvecs * (1.0 / np.sqrt(eigvals))[None, :]) @ eigvecs.T
    w_inv = (eigvecs * np.sqrt(eigvals)[None, :]) @ eigvecs.T

    theta_w = theta_c @ w_mat
    a_w = a_mat @ w_inv

    # Keep Column 0 positively aligned with empirical mean performance during iterations
    if np.std(theta_w[:, 0]) > 1e-8 and np.std(mean_resp_by_subj) > 1e-8:
        if float(np.corrcoef(theta_w[:, 0], mean_resp_by_subj)[0, 1]) < 0.0:
            theta_w[:, 0] *= -1.0
            a_w[:, 0] *= -1.0

    return theta_w, a_w, delta_new


def _apply_final_exploratory_rotation(
    theta: np.ndarray,
    a_mat: np.ndarray,
    rotation: str,
    mean_resp_by_subj: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Applies the chosen orthogonal post-convergence rotation preserving ``A @ Theta^T`` exactly."""
    k_dims = a_mat.shape[1]
    if k_dims <= 1 or rotation == "none":
        if float(np.mean(a_mat[:, 0])) < 0.0:
            a_mat = -a_mat
            theta = -theta
        return theta, a_mat

    if rotation == "varimax":
        R = _kaiser_varimax_rotation(a_mat)
        a_rot = a_mat @ R
        th_rot = theta @ R
        # Order dimensions by descending loading energy (sum of squared discriminations)
        order = np.argsort(-np.sum(a_rot * a_rot, axis=0))
        a_rot = a_rot[:, order]
        th_rot = th_rot[:, order]
    else:
        # First align to principal axes of A via SVD (Dim 1 = maximum common discrimination)
        _, _, vt_a = np.linalg.svd(a_mat, full_matrices=False)
        R_pca = vt_a.T
        a_rot = a_mat @ R_pca
        th_rot = theta @ R_pca

        if rotation == "general_first" and k_dims >= 3:
            # Keep Dim 1 locked as General Ability; apply Varimax strictly on secondary dims 2..K
            R_sec = _kaiser_varimax_rotation(a_rot[:, 1:])
            a_sec = a_rot[:, 1:] @ R_sec
            th_sec = th_rot[:, 1:] @ R_sec
            sec_ord = np.argsort(-np.sum(a_sec * a_sec, axis=0))
            a_rot[:, 1:] = a_sec[:, sec_ord]
            th_rot[:, 1:] = th_sec[:, sec_ord]

    # Deterministic, human-friendly sign conventions:
    # - Dim 1: positively correlated with mean observed response across items
    if np.std(th_rot[:, 0]) > 1e-8 and np.std(mean_resp_by_subj) > 1e-8:
        if float(np.corrcoef(th_rot[:, 0], mean_resp_by_subj)[0, 1]) < 0.0:
            th_rot[:, 0] *= -1.0
            a_rot[:, 0] *= -1.0
    elif float(np.mean(a_rot[:, 0])) < 0.0:
        th_rot[:, 0] *= -1.0
        a_rot[:, 0] *= -1.0

    # - Secondary dims 2..K: largest-magnitude subject coordinate is positive
    for d_idx in range(1, k_dims):
        max_j = int(np.argmax(np.abs(th_rot[:, d_idx])))
        if th_rot[max_j, d_idx] < 0.0:
            th_rot[:, d_idx] *= -1.0
            a_rot[:, d_idx] *= -1.0

    return th_rot, a_rot


def _update_asymptotes_closed_form(
    y: np.ndarray,
    psi: np.ndarray,
    w_rob: np.ndarray,
    d0: np.ndarray,
    ub_d: np.ndarray,
    *,
    model_type: str,
    prior_d_eff: float,
    prior_c_eff: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact closed-form vectorized IRLS update for item floor ``c_i`` and ceiling ``d_i``."""
    n_items = y.shape[0]
    if model_type == "2pl":
        return np.zeros(n_items, dtype=np.float64), np.ones(n_items, dtype=np.float64)

    if model_type == "3pl-upper":
        w_psi = w_rob * psi
        num = np.sum(w_psi * y, axis=1) + prior_d_eff * d0
        den = np.sum(w_psi * psi, axis=1) + prior_d_eff
        d_new = np.clip(num / np.maximum(den, 1e-8), 0.02, ub_d)
        return np.zeros(n_items, dtype=np.float64), d_new

    # 4PL: P_hat = (1 - psi) * c + psi * d  (exact vectorized 2x2 weighted linear solve per item)
    om_psi = 1.0 - psi
    h00 = np.sum(w_rob * om_psi * om_psi, axis=1) + prior_c_eff
    h01 = np.sum(w_rob * om_psi * psi, axis=1)
    h11 = np.sum(w_rob * psi * psi, axis=1) + prior_d_eff
    b0 = np.sum(w_rob * om_psi * y, axis=1)
    b1 = np.sum(w_rob * psi * y, axis=1) + prior_d_eff * d0

    det = np.maximum(h00 * h11 - h01 * h01, 1e-10)
    c_new = (h11 * b0 - h01 * b1) / det
    d_new = (h00 * b1 - h01 * b0) / det

    d_new = np.clip(d_new, 0.04, ub_d)
    c_new = np.clip(c_new, 0.0, np.minimum(0.90, d_new - 0.02))
    return c_new, d_new


# =============================================================================
# 3. MAIN ESTIMATOR CLASS: `MultidimensionalIRT`
# =============================================================================
class MultidimensionalIRT:
    """Vectorized Alternating Bayes-Modal Continuous MIRT Estimator.

    Supports both ``mode="exploratory"`` (K dense orthogonal latent traits) and
    ``mode="bifactor"`` (1 General trait + S group-specific orthogonal traits).
    """

    def __init__(self, config: MIRTConfig | None = None) -> None:
        self.config = config or MIRTConfig()
        self.result_: MIRTResult | None = None

    def fit(
        self,
        responses_df: pd.DataFrame,
        *,
        item_groups: pd.Series | list[str] | np.ndarray | None = None,
        subjects_meta: pd.DataFrame | None = None,
        verbose: bool = True,
    ) -> MIRTResult:
        """Fits Continuous Exploratory or Confirmatory Bifactor MIRT to ``responses_df``.

        Args:
            responses_df: Wide DataFrame ``(n_items x n_subjects)`` indexed by ``item_id``
                with continuous response probabilities in ``[0, 1]``.
            item_groups: Required when ``config.mode == "bifactor"``. Group label for every
                item in ``responses_df`` (e.g., COCO ``supercategory`` or wildfire biome).
            subjects_meta: Optional DataFrame keyed by ``subject_id`` to merge descriptive
                columns (e.g., ``model_name``, ``paradigm``, ``epoch``, ``burn_iou``) onto
                ``result.subject_abilities``.
            verbose: Print concise progress and fit summary.

        Returns:
            :class:`MIRTResult` with Reckase item parameters, subject latent coordinates,
            convergence trace, and (in bifactor mode) per-group ECV breakdown.
        """
        cfg = self.config
        item_ids = [str(i) for i in responses_df.index]
        subj_ids = [str(c) for c in responses_df.columns]
        y = np.clip(responses_df.fillna(0.0).to_numpy(dtype=np.float64), 0.0, 1.0)
        n_items, n_subjs = y.shape

        if n_items < 10 or n_subjs < 4:
            raise ValueError(f"MIRT requires >= 10 items and >= 4 subjects; got ({n_items}, {n_subjs}).")

        if cfg.mode == "exploratory":
            res = self._fit_exploratory(y, item_ids, subj_ids, subjects_meta=subjects_meta, verbose=verbose)
        else:
            if item_groups is None:
                raise ValueError("`item_groups` must be provided when `config.mode == 'bifactor'`.")
            if isinstance(item_groups, pd.Series) and len(item_groups) == n_items:
                # Reindex by item_id if index matches; otherwise align positionally
                if set(item_groups.index.astype(str)) == set(item_ids):
                    grp_arr = item_groups.copy()
                    grp_arr.index = grp_arr.index.astype(str)
                    grp_labels = grp_arr.reindex(item_ids).astype(str).to_numpy()
                else:
                    grp_labels = item_groups.astype(str).to_numpy()
            else:
                grp_labels = np.asarray(item_groups, dtype=str)
                if len(grp_labels) != n_items:
                    raise ValueError(f"item_groups length {len(grp_labels)} != responses_df rows {n_items}.")
            res = self._fit_bifactor(y, item_ids, subj_ids, grp_labels, subjects_meta=subjects_meta, verbose=verbose)

        self.result_ = res
        return res

    # -------------------------------------------------------------------------
    # EXPLORATORY MIRT SOLVER
    # -------------------------------------------------------------------------
    def _fit_exploratory(
        self,
        y: np.ndarray,
        item_ids: list[str],
        subj_ids: list[str],
        *,
        subjects_meta: pd.DataFrame | None,
        verbose: bool,
    ) -> MIRTResult:
        cfg = self.config
        n_items, n_subjs = y.shape
        k_dims = min(cfg.n_dims, max(1, n_subjs - 2))
        mean_resp_subj = np.mean(y, axis=0)

        # Empirical ceiling anchor & right-censored upper bound (adapts cleanly to modest M)
        q_ceil = min(97.5, 100.0 * (1.0 - 1.0 / max(n_subjs, 2)))
        d0 = np.clip(np.percentile(y, q_ceil, axis=1), 0.02, 0.995)
        ub_d = np.minimum(1.0, np.maximum(d0 + 0.22, d0 * 1.25))
        if cfg.model_type == "2pl":
            c = np.zeros(n_items, dtype=np.float64)
            d = np.ones(n_items, dtype=np.float64)
        else:
            c = np.zeros(n_items, dtype=np.float64)
            d = d0.copy()

        # Scale-invariant MAP prior weights
        lam_th = cfg.prior_theta * max(1.0, n_items / 500.0)
        lam_a = cfg.prior_a * max(1.0, n_subjs / 50.0)
        lam_del = cfg.prior_delta * max(1.0, n_subjs / 50.0)
        lam_d = cfg.prior_d * max(1.0, n_subjs / 40.0)
        lam_c = cfg.prior_c * max(1.0, n_subjs / 40.0)

        # SVD warm-start in scaled logit space
        y_rel = np.clip(y / np.maximum(d[:, None], 0.05), 0.015, 0.985)
        logits_0 = np.log(y_rel / (1.0 - y_rel))
        delta = np.clip(np.mean(logits_0, axis=1), -cfg.delta_bound, cfg.delta_bound)
        logits_c = logits_0 - delta[:, None]

        u_svd, s_svd, vt_svd = np.linalg.svd(logits_c, full_matrices=False)
        theta = (vt_svd[:k_dims].T * np.sqrt(float(n_subjs))).astype(np.float64)
        a_mat = (u_svd[:, :k_dims] * (s_svd[:k_dims] / np.sqrt(float(n_subjs)))[None, :]).astype(np.float64)
        a_mat = np.clip(a_mat, -cfg.a_max * 0.6, cfg.a_max * 0.6)
        theta, a_mat, delta = _whiten_and_absorb(theta, a_mat, delta, mean_resp_subj)

        def _eval_obj(
            th_cur: np.ndarray, a_cur: np.ndarray, del_cur: np.ndarray, c_cur: np.ndarray, d_cur: np.ndarray
        ) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
            psi = _sigmoid(a_cur @ th_cur.T + del_cur[:, None])
            p_hat = c_cur[:, None] + (d_cur - c_cur)[:, None] * psi
            resid = p_hat - y
            h_loss, w_rob = _pseudo_huber_loss_and_weights(resid, cfg.huber_delta)
            reg = (
                0.5 * lam_th * float(np.sum(th_cur * th_cur))
                + 0.5 * lam_a * float(np.sum(a_cur * a_cur))
                + 0.5 * lam_del * float(np.sum(del_cur * del_cur))
                + (0.5 * lam_d * float(np.sum((d_cur - d0) ** 2)) if cfg.model_type != "2pl" else 0.0)
                + (0.5 * lam_c * float(np.sum(c_cur * c_cur)) if cfg.model_type == "4pl" else 0.0)
            )
            return h_loss + reg, psi, resid, w_rob

        obj_cur, psi, resid, w_rob = _eval_obj(theta, a_mat, delta, c, d)
        prior_phi_diag = np.array([lam_a] * k_dims + [lam_del], dtype=np.float64)
        prior_phi_mat = np.diag(prior_phi_diag + cfg.damping_init)
        eye_th = np.eye(k_dims, dtype=np.float64)
        hist_rows: list[dict[str, Any]] = []

        for it in range(1, cfg.max_iter + 1):
            obj_start = obj_cur

            # --- Step 1: Vectorized Batched Gauss-Newton Update for Items (A, delta) ---
            th_aug = np.hstack([theta, np.ones((n_subjs, 1), dtype=np.float64)])  # (M, K+1)
            th_outer = (th_aug[:, :, None] * th_aug[:, None, :]).reshape(n_subjs, (k_dims + 1) ** 2)
            s_grad = (d - c)[:, None] * psi * (1.0 - psi)
            q_mat = w_rob * (s_grad * s_grad)

            phi_cur = np.hstack([a_mat, delta[:, None]])  # (N, K+1)
            g_phi = (w_rob * s_grad * resid) @ th_aug + phi_cur * prior_phi_diag[None, :]
            h_phi = (q_mat @ th_outer).reshape(n_items, k_dims + 1, k_dims + 1)
            h_phi += prior_phi_mat[None, :, :]

            step_phi = np.linalg.solve(h_phi, g_phi[..., None])[..., 0]
            step_phi = np.clip(step_phi, -1.5, 1.5)

            for ls_scale in (1.0, 0.5, 0.25, 0.1):
                phi_try = phi_cur - ls_scale * step_phi
                a_try = np.clip(phi_try[:, :k_dims], -cfg.a_max, cfg.a_max)
                del_try = np.clip(phi_try[:, k_dims], -cfg.delta_bound, cfg.delta_bound)
                obj_try, psi_try, res_try, w_try = _eval_obj(theta, a_try, del_try, c, d)
                if obj_try <= obj_cur + 1e-9:
                    a_mat, delta = a_try, del_try
                    obj_cur, psi, resid, w_rob = obj_try, psi_try, res_try, w_try
                    break

            # --- Step 2: Exact Closed-Form Ceiling / Floor Update (c, d) ---
            if cfg.model_type != "2pl":
                c_try, d_try = _update_asymptotes_closed_form(
                    y, psi, w_rob, d0, ub_d,
                    model_type=cfg.model_type, prior_d_eff=lam_d, prior_c_eff=lam_c,
                )
                obj_try, psi_try, res_try, w_try = _eval_obj(theta, a_mat, delta, c_try, d_try)
                if obj_try <= obj_cur + 1e-9:
                    c, d = c_try, d_try
                    obj_cur, psi, resid, w_rob = obj_try, psi_try, res_try, w_try

            # --- Step 3: Vectorized Batched Gauss-Newton Update for Subjects (Theta) ---
            s_grad = (d - c)[:, None] * psi * (1.0 - psi)
            q_mat = w_rob * (s_grad * s_grad)
            a_outer = (a_mat[:, :, None] * a_mat[:, None, :]).reshape(n_items, k_dims * k_dims)

            g_th = (w_rob * s_grad * resid).T @ a_mat + lam_th * theta  # (M, K)
            h_th = (q_mat.T @ a_outer).reshape(n_subjs, k_dims, k_dims)
            h_th += (lam_th + cfg.damping_init) * eye_th[None, :, :]

            step_th = np.linalg.solve(h_th, g_th[..., None])[..., 0]
            step_th = np.clip(step_th, -1.2, 1.2)

            for ls_scale in (1.0, 0.5, 0.25, 0.1):
                th_try = np.clip(theta - ls_scale * step_th, -cfg.theta_bound, cfg.theta_bound)
                obj_try, psi_try, res_try, w_try = _eval_obj(th_try, a_mat, delta, c, d)
                if obj_try <= obj_cur + 1e-9:
                    theta = th_try
                    obj_cur, psi, resid, w_rob = obj_try, psi_try, res_try, w_try
                    break

            # --- Step 4: Exact Identifiability Re-Whitening (Preserves P_hat!) ---
            theta, a_mat, delta = _whiten_and_absorb(theta, a_mat, delta, mean_resp_subj)
            a_mat = np.clip(a_mat, -cfg.a_max, cfg.a_max)
            delta = np.clip(delta, -cfg.delta_bound, cfg.delta_bound)
            theta = np.clip(theta, -cfg.theta_bound, cfg.theta_bound)
            obj_cur, psi, resid, w_rob = _eval_obj(theta, a_mat, delta, c, d)

            rmse_cur = float(np.sqrt(np.mean(resid * resid)))
            rel_impr = (obj_start - obj_cur) / max(abs(obj_start), 1e-9)
            hist_rows.append({"iter": it, "objective": obj_cur, "rmse": rmse_cur, "rel_improvement": rel_impr})

            if it >= 5 and abs(rel_impr) < cfg.tol:
                break

        # Final orthogonal rotation (preserves P_hat, MDISC, and MDIFF exactly)
        theta, a_mat = _apply_final_exploratory_rotation(theta, a_mat, cfg.rotation, mean_resp_subj)

        # Final predictions & Reckase multidimensional item geometry
        psi = _sigmoid(a_mat @ theta.T + delta[:, None])
        p_hat = c[:, None] + (d - c)[:, None] * psi
        resid = p_hat - y

        mdisc = np.linalg.norm(a_mat, axis=1)
        safe_mdisc = np.maximum(mdisc, 1e-6)
        mdiff = -delta / safe_mdisc
        cos_alpha = a_mat / safe_mdisc[:, None]

        item_mse = np.mean(resid * resid, axis=1)
        var_w = np.maximum(p_hat * (1.0 - p_hat), cfg.var_floor)
        outfit_by_subj = np.mean((resid * resid) / var_w, axis=0)

        dim_names = [f"theta_{k + 1}" for k in range(k_dims)]
        item_dict: dict[str, Any] = {"item_id": item_ids}
        for k in range(k_dims):
            item_dict[f"a_{k + 1}"] = a_mat[:, k].astype(np.float32)
        item_dict["delta"] = delta.astype(np.float32)
        item_dict["c"] = c.astype(np.float32)
        item_dict["d"] = d.astype(np.float32)
        item_dict["mdisc"] = mdisc.astype(np.float32)
        item_dict["mdiff"] = mdiff.astype(np.float32)
        for k in range(k_dims):
            item_dict[f"cos_alpha_{k + 1}"] = cos_alpha[:, k].astype(np.float32)
        item_dict["item_mse"] = item_mse.astype(np.float32)
        df_items = pd.DataFrame(item_dict)

        df_subjs = self._build_subject_table(subj_ids, theta, dim_names, outfit_by_subj, y, subjects_meta)
        fit_summary = self._compute_fit_summary(y, resid, outfit_by_subj, n_iters=len(hist_rows), k_eff=k_dims)

        if verbose:
            print(
                f"[MIRT Exploratory | K={k_dims} | {cfg.model_type} | rot='{cfg.rotation}'] "
                f"RMSE={fit_summary['rmse']:.4f} | R^2={fit_summary['r2']:.4f} | "
                f"Outfit={fit_summary['mean_outfit_mse']:.4f} ({len(hist_rows)} iters)"
            )

        return MIRTResult(
            mode="exploratory",
            n_dims=k_dims,
            dim_names=dim_names,
            item_params=df_items,
            subject_abilities=df_subjs,
            fit_summary=fit_summary,
            history=pd.DataFrame(hist_rows),
            config=cfg,
        )

    # -------------------------------------------------------------------------
    # CONFIRMATORY BIFACTOR MIRT SOLVER
    # -------------------------------------------------------------------------
    def _fit_bifactor(
        self,
        y: np.ndarray,
        item_ids: list[str],
        subj_ids: list[str],
        group_labels: np.ndarray,
        *,
        subjects_meta: pd.DataFrame | None,
        verbose: bool,
    ) -> MIRTResult:
        cfg = self.config
        n_items, n_subjs = y.shape
        mean_resp_subj = np.mean(y, axis=0)

        group_names = sorted(pd.unique(group_labels).tolist())
        n_groups = len(group_names)
        if n_groups < 2:
            raise ValueError(f"Bifactor MIRT requires >= 2 distinct item groups; found {group_names}.")
        grp_to_idx = {g: idx for idx, g in enumerate(group_names)}
        grp_idx_arr = np.array([grp_to_idx[g] for g in group_labels], dtype=np.int64)
        grp_masks = [np.where(grp_idx_arr == g)[0] for g in range(n_groups)]

        # Asymptote initialization (adapts cleanly to modest M)
        q_ceil = min(97.5, 100.0 * (1.0 - 1.0 / max(n_subjs, 2)))
        d0 = np.clip(np.percentile(y, q_ceil, axis=1), 0.02, 0.995)
        ub_d = np.minimum(1.0, np.maximum(d0 + 0.22, d0 * 1.25))
        c = np.zeros(n_items, dtype=np.float64)
        d = np.ones(n_items, dtype=np.float64) if cfg.model_type == "2pl" else d0.copy()

        # Scale-invariant MAP priors
        lam_th = cfg.prior_theta * max(1.0, n_items / 500.0)
        lam_a = cfg.prior_a * max(1.0, n_subjs / 50.0)
        lam_del = cfg.prior_delta * max(1.0, n_subjs / 50.0)
        lam_d = cfg.prior_d * max(1.0, n_subjs / 40.0)
        lam_c = cfg.prior_c * max(1.0, n_subjs / 40.0)

        # Warm-start: 1D SVD for General factor + per-group residual SVD for Specific factors
        y_rel = np.clip(y / np.maximum(d[:, None], 0.05), 0.015, 0.985)
        logits_0 = np.log(y_rel / (1.0 - y_rel))
        delta = np.clip(np.mean(logits_0, axis=1), -cfg.delta_bound, cfg.delta_bound)
        logits_c = logits_0 - delta[:, None]

        u1, s1, vt1 = np.linalg.svd(logits_c, full_matrices=False)
        th_g = vt1[0] * np.sqrt(float(n_subjs))
        a_g = u1[:, 0] * (s1[0] / np.sqrt(float(n_subjs)))
        if np.std(th_g) > 1e-8 and np.std(mean_resp_subj) > 1e-8:
            if float(np.corrcoef(th_g, mean_resp_subj)[0, 1]) < 0.0:
                th_g = -th_g
                a_g = -a_g
        a_g = np.clip(a_g, 0.10, cfg.a_max * 0.6)

        # Specific group warm-start from 1D logit residuals within each group
        resid_1d = logits_c - np.outer(a_g, th_g)
        theta_all = np.zeros((n_subjs, 1 + n_groups), dtype=np.float64)
        theta_all[:, 0] = th_g
        a_s = np.zeros(n_items, dtype=np.float64)

        for g, idx_g in enumerate(grp_masks):
            if len(idx_g) < 3:
                continue
            ug, sg, vtg = np.linalg.svd(resid_1d[idx_g], full_matrices=False)
            th_sg = vtg[0] * np.sqrt(float(n_subjs))
            # Project orthogonal to general factor
            th_sg -= np.mean(th_sg)
            th_sg -= (np.dot(th_sg, th_g) / max(np.dot(th_g, th_g), 1e-8)) * th_g
            sd_sg = float(np.std(th_sg))
            if sd_sg > 1e-6:
                th_sg /= sd_sg
            a_sg = np.clip(ug[:, 0] * (sg[0] / np.sqrt(float(n_subjs))), -cfg.a_max * 0.5, cfg.a_max * 0.5)
            if float(np.mean(a_sg)) < 0.0:
                a_sg = -a_sg
                th_sg = -th_sg
            theta_all[:, 1 + g] = th_sg
            a_s[idx_g] = a_sg

        def _compute_z_bifactor(
            th_cur: np.ndarray, ag_cur: np.ndarray, as_cur: np.ndarray, del_cur: np.ndarray
        ) -> np.ndarray:
            z_mat = np.outer(ag_cur, th_cur[:, 0]) + del_cur[:, None]
            for g_i, idx_g in enumerate(grp_masks):
                z_mat[idx_g] += np.outer(as_cur[idx_g], th_cur[:, 1 + g_i])
            return z_mat

        def _eval_obj_bf(
            th_cur: np.ndarray,
            ag_cur: np.ndarray,
            as_cur: np.ndarray,
            del_cur: np.ndarray,
            c_cur: np.ndarray,
            d_cur: np.ndarray,
        ) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
            psi = _sigmoid(_compute_z_bifactor(th_cur, ag_cur, as_cur, del_cur))
            p_hat = c_cur[:, None] + (d_cur - c_cur)[:, None] * psi
            resid = p_hat - y
            h_loss, w_rob = _pseudo_huber_loss_and_weights(resid, cfg.huber_delta)
            reg = (
                0.5 * lam_th * float(np.sum(th_cur * th_cur))
                + 0.5 * lam_a * float(np.sum(ag_cur * ag_cur) + np.sum(as_cur * as_cur))
                + 0.5 * lam_del * float(np.sum(del_cur * del_cur))
                + (0.5 * lam_d * float(np.sum((d_cur - d0) ** 2)) if cfg.model_type != "2pl" else 0.0)
                + (0.5 * lam_c * float(np.sum(c_cur * c_cur)) if cfg.model_type == "4pl" else 0.0)
            )
            return h_loss + reg, psi, resid, w_rob

        def _project_bifactor_identifiability(
            th_cur: np.ndarray, ag_cur: np.ndarray, as_cur: np.ndarray, del_cur: np.ndarray
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            th_out = th_cur.copy()
            ag_out = ag_cur.copy()
            as_out = as_cur.copy()
            del_out = del_cur.copy()

            # 1. Standardize General factor (mean 0, std 1, positive ability sign)
            mu_g = float(np.mean(th_out[:, 0]))
            th_out[:, 0] -= mu_g
            del_out += ag_out * mu_g
            sd_g = max(float(np.std(th_out[:, 0])), 1e-4)
            th_out[:, 0] /= sd_g
            ag_out *= sd_g
            if np.std(mean_resp_subj) > 1e-8 and float(np.corrcoef(th_out[:, 0], mean_resp_subj)[0, 1]) < 0.0:
                th_out[:, 0] *= -1.0
                ag_out *= -1.0

            g_dot = max(float(np.dot(th_out[:, 0], th_out[:, 0])), 1e-8)

            # 2. Center, orthogonalize against General factor, and standardize each Specific factor
            for g_i, idx_g in enumerate(grp_masks):
                col = 1 + g_i
                mu_s = float(np.mean(th_out[:, col]))
                th_out[:, col] -= mu_s
                del_out[idx_g] += as_out[idx_g] * mu_s

                beta = float(np.dot(th_out[:, col], th_out[:, 0])) / g_dot
                th_out[:, col] -= beta * th_out[:, 0]
                ag_out[idx_g] += beta * as_out[idx_g]

                sd_s = float(np.std(th_out[:, col]))
                if sd_s > 1e-4:
                    th_out[:, col] /= sd_s
                    as_out[idx_g] *= sd_s

                if float(np.mean(as_out[idx_g])) < 0.0:
                    as_out[idx_g] *= -1.0
                    th_out[:, col] *= -1.0

            ag_out = np.clip(ag_out, 0.05, cfg.a_max)
            as_out = np.clip(as_out, -cfg.a_max, cfg.a_max)
            del_out = np.clip(del_out, -cfg.delta_bound, cfg.delta_bound)
            th_out = np.clip(th_out, -cfg.theta_bound, cfg.theta_bound)
            return th_out, ag_out, as_out, del_out

        theta_all, a_g, a_s, delta = _project_bifactor_identifiability(theta_all, a_g, a_s, delta)
        obj_cur, psi, resid, w_rob = _eval_obj_bf(theta_all, a_g, a_s, delta, c, d)

        prior_phi3 = np.array([lam_a, lam_a, lam_del], dtype=np.float64)
        prior_phi3_mat = np.diag(prior_phi3 + cfg.damping_init)
        k_tot = 1 + n_groups
        eye_th = np.eye(k_tot, dtype=np.float64)
        hist_rows: list[dict[str, Any]] = []

        for it in range(1, cfg.max_iter + 1):
            obj_start = obj_cur

            # --- Step 1: Per-Group Batched 3-Parameter Gauss-Newton Item Update (a_G, a_S, delta) ---
            s_grad = (d - c)[:, None] * psi * (1.0 - psi)
            q_mat = w_rob * (s_grad * s_grad)
            step_ag = np.zeros_like(a_g)
            step_as = np.zeros_like(a_s)
            step_del = np.zeros_like(delta)

            for g_i, idx_g in enumerate(grp_masks):
                if len(idx_g) == 0:
                    continue
                th_g_aug = np.column_stack([theta_all[:, 0], theta_all[:, 1 + g_i], np.ones(n_subjs)])
                th_g_outer = (th_g_aug[:, :, None] * th_g_aug[:, None, :]).reshape(n_subjs, 9)
                phi_g = np.column_stack([a_g[idx_g], a_s[idx_g], delta[idx_g]])

                g_phi = (w_rob[idx_g] * s_grad[idx_g] * resid[idx_g]) @ th_g_aug + phi_g * prior_phi3[None, :]
                h_phi = (q_mat[idx_g] @ th_g_outer).reshape(len(idx_g), 3, 3)
                h_phi += prior_phi3_mat[None, :, :]

                st_g = np.clip(np.linalg.solve(h_phi, g_phi[..., None])[..., 0], -1.5, 1.5)
                step_ag[idx_g] = st_g[:, 0]
                step_as[idx_g] = st_g[:, 1]
                step_del[idx_g] = st_g[:, 2]

            for ls_scale in (1.0, 0.5, 0.25, 0.1):
                ag_try = np.clip(a_g - ls_scale * step_ag, 0.05, cfg.a_max)
                as_try = np.clip(a_s - ls_scale * step_as, -cfg.a_max, cfg.a_max)
                del_try = np.clip(delta - ls_scale * step_del, -cfg.delta_bound, cfg.delta_bound)
                obj_try, psi_try, res_try, w_try = _eval_obj_bf(theta_all, ag_try, as_try, del_try, c, d)
                if obj_try <= obj_cur + 1e-9:
                    a_g, a_s, delta = ag_try, as_try, del_try
                    obj_cur, psi, resid, w_rob = obj_try, psi_try, res_try, w_try
                    break

            # --- Step 2: Closed-Form Ceiling / Floor Update ---
            if cfg.model_type != "2pl":
                c_try, d_try = _update_asymptotes_closed_form(
                    y, psi, w_rob, d0, ub_d,
                    model_type=cfg.model_type, prior_d_eff=lam_d, prior_c_eff=lam_c,
                )
                obj_try, psi_try, res_try, w_try = _eval_obj_bf(theta_all, a_g, a_s, delta, c_try, d_try)
                if obj_try <= obj_cur + 1e-9:
                    c, d = c_try, d_try
                    obj_cur, psi, resid, w_rob = obj_try, psi_try, res_try, w_try

            # --- Step 3: Exact Arrow-Head Gauss-Newton Subject Update (theta_G + S specific traits) ---
            s_grad = (d - c)[:, None] * psi * (1.0 - psi)
            wsr = w_rob * s_grad * resid
            q_mat = w_rob * (s_grad * s_grad)

            g_th = lam_th * theta_all.copy()
            h_th = np.broadcast_to((lam_th + cfg.damping_init) * eye_th, (n_subjs, k_tot, k_tot)).copy()

            # General factor diagonal + gradient
            g_th[:, 0] += wsr.T @ a_g
            h_th[:, 0, 0] += q_mat.T @ (a_g * a_g)

            # Specific group blocks (off-diagonal only with column 0 -> exact arrow-head structure!)
            for g_i, idx_g in enumerate(grp_masks):
                if len(idx_g) == 0:
                    continue
                col = 1 + g_i
                as_g = a_s[idx_g]
                ag_g = a_g[idx_g]
                g_th[:, col] += wsr[idx_g].T @ as_g
                h_th[:, col, col] += q_mat[idx_g].T @ (as_g * as_g)
                cross = q_mat[idx_g].T @ (ag_g * as_g)
                h_th[:, 0, col] += cross
                h_th[:, col, 0] += cross

            step_th = np.clip(np.linalg.solve(h_th, g_th[..., None])[..., 0], -1.2, 1.2)
            for ls_scale in (1.0, 0.5, 0.25, 0.1):
                th_try = np.clip(theta_all - ls_scale * step_th, -cfg.theta_bound, cfg.theta_bound)
                obj_try, psi_try, res_try, w_try = _eval_obj_bf(th_try, a_g, a_s, delta, c, d)
                if obj_try <= obj_cur + 1e-9:
                    theta_all = th_try
                    obj_cur, psi, resid, w_rob = obj_try, psi_try, res_try, w_try
                    break

            # --- Step 4: Exact Bifactor Orthogonalization & Standardization ---
            theta_all, a_g, a_s, delta = _project_bifactor_identifiability(theta_all, a_g, a_s, delta)
            obj_cur, psi, resid, w_rob = _eval_obj_bf(theta_all, a_g, a_s, delta, c, d)

            rmse_cur = float(np.sqrt(np.mean(resid * resid)))
            rel_impr = (obj_start - obj_cur) / max(abs(obj_start), 1e-9)
            hist_rows.append({"iter": it, "objective": obj_cur, "rmse": rmse_cur, "rel_improvement": rel_impr})
            if it >= 5 and abs(rel_impr) < cfg.tol:
                break

        # Final predictions, Reckase geometry & Explained Common Variance (ECV)
        psi = _sigmoid(_compute_z_bifactor(theta_all, a_g, a_s, delta))
        p_hat = c[:, None] + (d - c)[:, None] * psi
        resid = p_hat - y

        mdisc = np.hypot(a_g, a_s)
        safe_mdisc = np.maximum(mdisc, 1e-6)
        mdiff = -delta / safe_mdisc
        cos_g = a_g / safe_mdisc
        cos_s = a_s / safe_mdisc
        item_mse = np.mean(resid * resid, axis=1)

        var_w = np.maximum(p_hat * (1.0 - p_hat), cfg.var_floor)
        outfit_by_subj = np.mean((resid * resid) / var_w, axis=0)

        sum_ag2 = float(np.sum(a_g * a_g))
        sum_as2 = float(np.sum(a_s * a_s))
        ecv_global = sum_ag2 / max(sum_ag2 + sum_as2, 1e-12)

        grp_rows: list[dict[str, Any]] = []
        for g_i, g_name in enumerate(group_names):
            idx_g = grp_masks[g_i]
            ag2 = float(np.sum(a_g[idx_g] ** 2))
            as2 = float(np.sum(a_s[idx_g] ** 2))
            grp_rows.append({
                "group": g_name,
                "n_items": int(len(idx_g)),
                "ecv_group": round(ag2 / max(ag2 + as2, 1e-12), 4),
                "mean_a_general": round(float(np.mean(a_g[idx_g])), 4),
                "mean_abs_a_specific": round(float(np.mean(np.abs(a_s[idx_g]))), 4),
                "mean_mdiff": round(float(np.mean(mdiff[idx_g])), 4),
                "mean_d_ceiling": round(float(np.mean(d[idx_g])), 4),
            })
        df_bf_sum = pd.DataFrame(grp_rows).sort_values("ecv_group", ascending=True).reset_index(drop=True)

        df_items = pd.DataFrame({
            "item_id": item_ids,
            "item_group": group_labels,
            "a_general": a_g.astype(np.float32),
            "a_specific": a_s.astype(np.float32),
            "delta": delta.astype(np.float32),
            "c": c.astype(np.float32),
            "d": d.astype(np.float32),
            "mdisc": mdisc.astype(np.float32),
            "mdiff": mdiff.astype(np.float32),
            "cos_alpha_general": cos_g.astype(np.float32),
            "cos_alpha_specific": cos_s.astype(np.float32),
            "item_mse": item_mse.astype(np.float32),
        })

        dim_names = ["theta_general"] + [f"theta_grp_{g}" for g in group_names]
        df_subjs = self._build_subject_table(subj_ids, theta_all, dim_names, outfit_by_subj, y, subjects_meta)
        fit_summary = self._compute_fit_summary(y, resid, outfit_by_subj, n_iters=len(hist_rows), k_eff=2)
        fit_summary["ecv_global"] = round(ecv_global, 5)
        fit_summary["n_groups"] = float(n_groups)

        if verbose:
            print(
                f"[MIRT Bifactor | 1+{n_groups} dims | {cfg.model_type}] "
                f"RMSE={fit_summary['rmse']:.4f} | R^2={fit_summary['r2']:.4f} | "
                f"ECV={ecv_global:.4f} | Outfit={fit_summary['mean_outfit_mse']:.4f} ({len(hist_rows)} iters)"
            )

        return MIRTResult(
            mode="bifactor",
            n_dims=k_tot,
            dim_names=dim_names,
            item_params=df_items,
            subject_abilities=df_subjs,
            fit_summary=fit_summary,
            history=pd.DataFrame(hist_rows),
            config=cfg,
            bifactor_summary=df_bf_sum,
            ecv=ecv_global,
            group_names=group_names,
        )

    # -------------------------------------------------------------------------
    # ANCHORED ZERO-SHOT SCORING FOR NEW / OOD SUBJECTS
    # -------------------------------------------------------------------------
    def score_subjects(
        self,
        responses_new: pd.DataFrame,
        *,
        mirt_result: MIRTResult | None = None,
        n_iter: int = 12,
    ) -> pd.DataFrame:
        """Scores new subjects/models against a FIXED fitted MIRT item bank (zero item drift)."""
        res = mirt_result or self.result_
        if res is None:
            raise RuntimeError("Fit MultidimensionalIRT first or pass `mirt_result`.")
        if res.mode != "exploratory":
            raise NotImplementedError("Anchored scoring is currently implemented for exploratory MIRT banks.")

        cfg = res.config
        k_dims = res.n_dims
        df_ip = res.item_params.set_index("item_id")
        common_ids = [str(i) for i in responses_new.index if str(i) in df_ip.index]
        if len(common_ids) < 10:
            raise ValueError(f"Only {len(common_ids)} overlapping items found with fitted MIRT bank.")

        ip_sub = df_ip.reindex(common_ids)
        a_mat = np.column_stack([ip_sub[f"a_{k + 1}"].to_numpy(dtype=np.float64) for k in range(k_dims)])
        delta = ip_sub["delta"].to_numpy(dtype=np.float64)
        c = ip_sub["c"].to_numpy(dtype=np.float64)
        d = ip_sub["d"].to_numpy(dtype=np.float64)

        subj_ids = [str(c_name) for c_name in responses_new.columns]
        y = np.clip(responses_new.loc[common_ids].fillna(0.0).to_numpy(dtype=np.float64), 0.0, 1.0)
        n_items, n_subjs = y.shape

        lam_th = cfg.prior_theta * max(1.0, n_items / 500.0)
        theta = np.zeros((n_subjs, k_dims), dtype=np.float64)
        a_outer = (a_mat[:, :, None] * a_mat[:, None, :]).reshape(n_items, k_dims * k_dims)
        eye_th = np.eye(k_dims, dtype=np.float64)

        for _ in range(n_iter):
            psi = _sigmoid(a_mat @ theta.T + delta[:, None])
            p_hat = c[:, None] + (d - c)[:, None] * psi
            resid = p_hat - y
            _, w_rob = _pseudo_huber_loss_and_weights(resid, cfg.huber_delta)
            s_grad = (d - c)[:, None] * psi * (1.0 - psi)
            q_mat = w_rob * (s_grad * s_grad)

            g_th = (w_rob * s_grad * resid).T @ a_mat + lam_th * theta
            h_th = (q_mat.T @ a_outer).reshape(n_subjs, k_dims, k_dims) + (lam_th + cfg.damping_init) * eye_th[None, :, :]
            step_th = np.clip(np.linalg.solve(h_th, g_th[..., None])[..., 0], -1.0, 1.0)
            theta = np.clip(theta - step_th, -cfg.theta_bound, cfg.theta_bound)

        psi = _sigmoid(a_mat @ theta.T + delta[:, None])
        p_hat = c[:, None] + (d - c)[:, None] * psi
        resid = p_hat - y
        var_w = np.maximum(p_hat * (1.0 - p_hat), cfg.var_floor)
        outfit = np.mean((resid * resid) / var_w, axis=0)
        return self._build_subject_table(subj_ids, theta, res.dim_names, outfit, y, subjects_meta=None)

    # -------------------------------------------------------------------------
    # INTERNAL TABLE & FIT SUMMARY HELPERS
    # -------------------------------------------------------------------------
    @staticmethod
    def _build_subject_table(
        subj_ids: list[str],
        theta_mat: np.ndarray,
        dim_names: list[str],
        outfit_vec: np.ndarray,
        y: np.ndarray,
        subjects_meta: pd.DataFrame | None,
    ) -> pd.DataFrame:
        data: dict[str, Any] = {"subject_id": subj_ids}
        for k, dname in enumerate(dim_names):
            data[dname] = theta_mat[:, k].astype(np.float64)
        data["outfit_mse"] = outfit_vec.astype(np.float64)
        data["mean_response"] = np.mean(y, axis=0).astype(np.float64)
        df_s = pd.DataFrame(data)

        if subjects_meta is not None and not subjects_meta.empty:
            sm = subjects_meta.copy()
            key_c = "subject_id" if "subject_id" in sm.columns else sm.columns[0]
            sm[key_c] = sm[key_c].astype(str)
            extra_cols = [c for c in sm.columns if c != key_c and c not in df_s.columns]
            if extra_cols:
                df_s = df_s.merge(sm[[key_c, *extra_cols]], left_on="subject_id", right_on=key_c, how="left")
                if key_c != "subject_id" and key_c in df_s.columns:
                    df_s = df_s.drop(columns=[key_c])
        return df_s

    @staticmethod
    def _compute_fit_summary(
        y: np.ndarray,
        resid: np.ndarray,
        outfit_vec: np.ndarray,
        *,
        n_iters: int,
        k_eff: int,
    ) -> dict[str, float]:
        n_items, n_subjs = y.shape
        mse = float(np.mean(resid * resid))
        rmse = float(np.sqrt(mse))
        mae = float(np.mean(np.abs(resid)))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2 = float(1.0 - np.sum(resid * resid) / max(ss_tot, 1e-12))
        n_obs = float(n_items * n_subjs)
        n_params = float(n_items * (k_eff + 2) + n_subjs * k_eff)
        bic_gauss = n_obs * float(np.log(max(mse, 1e-12))) + n_params * float(np.log(max(n_obs, 2.0)))
        return {
            "n_items": float(n_items),
            "n_subjects": float(n_subjs),
            "n_iters": float(n_iters),
            "mse": mse,
            "rmse": rmse,
            "mae": mae,
            "r2": r2,
            "mean_outfit_mse": float(np.mean(outfit_vec)),
            "median_outfit_mse": float(np.median(outfit_vec)),
            "bic_gaussian": bic_gauss,
        }


# =============================================================================
# 4. PUBLICATION VISUALIZATION HELPERS FOR MIRT
# =============================================================================
def plot_mirt_capability_map(
    mirt_res: MIRTResult,
    *,
    x_dim: str = "theta_1",
    y_dim: str = "theta_2",
    x_label: str | None = None,
    y_label: str | None = None,
    group_col: str | None = None,
    paradigm_col: str = "paradigm",
    feature_correlations: pd.DataFrame | None = None,
    top_k_arrows: int = 6,
    title: str | None = None,
    out_dir: str | Path | None = None,
    stem: str = "fig_mirt_capability_map",
) -> Any:
    """Plots a 2D MIRT Model Capability Map (optionally summarizing longitudinal trajectories).

    When ``group_col`` (e.g., ``"model_name"``) is supplied on longitudinal trajectories,
    plots each model's converged terminal/peak point (large marker) plus a faint trajectory
    tail showing how the model moved across latent space during training!
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from irtxai.viz.style import get_group_colors, save_figure, use_publication_style

    df_s = mirt_res.subject_abilities.copy()
    if x_dim not in df_s.columns or y_dim not in df_s.columns:
        raise KeyError(f"Dimensions ({x_dim}, {y_dim}) not found in subject_abilities: {list(df_s.columns)}")

    with use_publication_style():
        fig, ax = plt.subplots(figsize=(8.6, 6.4))
        ax.axhline(0.0, color="#777777", linestyle=":", linewidth=0.9)
        ax.axvline(0.0, color="#777777", linestyle=":", linewidth=0.9)

        pts_x: list[float] = []
        pts_y: list[float] = []

        if group_col is not None and group_col in df_s.columns:
            # Summarize each model's terminal/peak coordinates + faint trajectory arrow
            models = list(dict.fromkeys(df_s[group_col].astype(str).tolist()))
            has_par = paradigm_col in df_s.columns and df_s[paradigm_col].notna().any()
            if has_par:
                pars = list(dict.fromkeys(df_s[paradigm_col].astype(str).tolist()))
                pal = get_group_colors(pars)
            else:
                pal = get_group_colors(models)

            seen_legend: set[str] = set()
            for m_name in models:
                sub = df_s[df_s[group_col].astype(str) == m_name]
                if "epoch" in sub.columns:
                    sub = sub.sort_values("epoch")
                par_lbl = str(sub[paradigm_col].iloc[0]) if has_par else m_name
                col = pal[par_lbl]

                # Faint trajectory line across second half of training
                if len(sub) >= 4:
                    tail = sub.iloc[len(sub) // 2 :]
                    ax.plot(tail[x_dim], tail[y_dim], color=col, alpha=0.28, linewidth=1.25, zorder=2)

                # Terminal converged coordinate (mean of last 5 epochs for stability)
                end_df = sub.tail(min(5, len(sub)))
                ex, ey = float(end_df[x_dim].mean()), float(end_df[y_dim].mean())
                pts_x.append(ex)
                pts_y.append(ey)

                lbl_leg = par_lbl if par_lbl not in seen_legend else None
                seen_legend.add(par_lbl)
                ax.scatter(
                    [ex], [ey], s=86, color=col, edgecolor="black", linewidth=0.65,
                    alpha=0.94, label=lbl_leg, zorder=5,
                )
                ax.annotate(
                    m_name, (ex, ey), textcoords="offset points", xytext=(5, 4),
                    fontsize=7.6, fontweight="bold", color="#111111", zorder=6, clip_on=False,
                )
            ax.legend(loc="best", frameon=True, fontsize=8.0)
        else:
            has_par = paradigm_col in df_s.columns and df_s[paradigm_col].notna().any()
            if has_par:
                pars = list(dict.fromkeys(df_s[paradigm_col].astype(str).tolist()))
                pal = get_group_colors(pars)
                for par in pars:
                    pm = df_s[paradigm_col].astype(str) == par
                    ax.scatter(
                        df_s.loc[pm, x_dim], df_s.loc[pm, y_dim], s=72, color=pal[par],
                        edgecolor="black", linewidth=0.55, alpha=0.92, label=par, zorder=4,
                    )
                ax.legend(loc="best", frameon=True, fontsize=8.0)
            else:
                ax.scatter(df_s[x_dim], df_s[y_dim], s=72, color="#1f77b4", edgecolor="black", linewidth=0.55, zorder=4)

            pts_x = df_s[x_dim].to_numpy(dtype=float).tolist()
            pts_y = df_s[y_dim].to_numpy(dtype=float).tolist()
            for r in df_s.itertuples(index=False):
                ax.annotate(
                    str(r.subject_id),
                    (float(getattr(r, x_dim)), float(getattr(r, y_dim))),
                    textcoords="offset points", xytext=(4, 4), fontsize=7.3, zorder=6,
                )

        # Optional physical covariate direction vectors from Explanatory MIRT correlations
        if feature_correlations is not None and not feature_correlations.empty and top_k_arrows > 0:
            cx_col = x_dim.replace("theta_", "cos_alpha_")
            cy_col = y_dim.replace("theta_", "cos_alpha_")
            if {cx_col, cy_col}.issubset(feature_correlations.columns):
                fc = feature_correlations[["feature", cx_col, cy_col]].dropna().copy()
                fc["_r"] = np.hypot(fc[cx_col], fc[cy_col])
                # Deduplicate nearly collinear arrows (<12 deg apart) so text labels never stack
                fc_sorted = fc.sort_values("_r", ascending=False)
                kept_arrows: list[pd.Series] = []
                kept_dirs: list[tuple[float, float]] = []

                for _, cand in fc_sorted.iterrows():
                    r_v = float(cand["_r"])
                    if r_v < 1e-4:
                        continue
                    ux, uy = float(cand[cx_col]) / r_v, float(cand[cy_col]) / r_v
                    if any((ux * kx + uy * ky) > 0.978 for kx, ky in kept_dirs):
                        continue
                    kept_arrows.append(cand)
                    kept_dirs.append((ux, uy))
                    if len(kept_arrows) >= top_k_arrows:
                        break
                fc_top = pd.DataFrame(kept_arrows)
                max_mod_r = max(float(np.max(np.hypot(pts_x, pts_y))) if pts_x else 1.0, 0.5)
                max_cov_r = max(float(fc_top["_r"].max()), 1e-3) if not fc_top.empty else 1.0
                scale_a = 0.72 * max_mod_r / max_cov_r
                for _, rf in fc_top.iterrows():
                    dx = float(rf[cx_col]) * scale_a
                    dy = float(rf[cy_col]) * scale_a
                    ax.annotate(
                        "", xy=(dx, dy), xytext=(0.0, 0.0),
                        arrowprops={"arrowstyle": "->", "color": "#b2182b", "lw": 1.3, "alpha": 0.72},
                        zorder=3,
                    )
                    ax.text(
                        dx * 1.09, dy * 1.09, str(rf["feature"]),
                        fontsize=7.3, color="#8c1515", style="italic", ha="center", va="center", zorder=5,
                    )
        # Expand right & top padding so rightmost model labels never clip against frame borders
        if pts_x and pts_y:
            x_lo, x_hi = ax.get_xlim()
            y_lo, y_hi = ax.get_ylim()
            ax.set_xlim(x_lo - 0.05 * (x_hi - x_lo), x_hi + 0.16 * (x_hi - x_lo))
            ax.set_ylim(y_lo - 0.05 * (y_hi - y_lo), y_hi + 0.08 * (y_hi - y_lo))
        ax.set_xlabel(x_label or x_dim)
        ax.set_ylabel(y_label or y_dim)
        ax.set_title(title or f"Continuous MIRT Latent Capability Map ({x_dim} vs. {y_dim})", fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.45)
        fig.tight_layout()

    if out_dir is not None:
        save_figure(fig, out_dir, stem, close=False)
    return fig


def plot_bifactor_ecv_and_profiles(
    mirt_res: MIRTResult,
    *,
    title: str | None = None,
    out_dir: str | Path | None = None,
    stem: str = "fig_mirt_bifactor_ecv",
) -> Any:
    """Plots per-group Explained Common Variance (ECV) and specific-factor specialization heatmap."""
    if mirt_res.mode != "bifactor" or mirt_res.bifactor_summary is None:
        raise ValueError("plot_bifactor_ecv_and_profiles requires a fitted Bifactor MIRTResult.")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from irtxai.viz.style import save_figure, use_publication_style

    bf = mirt_res.bifactor_summary.sort_values("ecv_group", ascending=True).reset_index(drop=True)
    with use_publication_style():
        fig, ax = plt.subplots(figsize=(8.6, max(4.2, 0.42 * len(bf) + 1.5)))
        y_pos = np.arange(len(bf))
        vals = bf["ecv_group"].to_numpy(dtype=float)
        ax.barh(y_pos, vals, color="#2b8cbe", edgecolor="black", linewidth=0.5, alpha=0.88)
        if mirt_res.ecv is not None:
            ax.axvline(mirt_res.ecv, color="#d62728", linestyle="--", linewidth=1.8, label=f"Global ECV = {mirt_res.ecv:.3f}")
        ax.set_yticks(y_pos)
        ax.set_yticklabels([f"{r['group']} (n={int(r['n_items']):,})" for _, r in bf.iterrows()])
        ax.set_xlim(0.0, 1.05)
        ax.set_xlabel("Explained Common Variance (ECV = General / Total Variance)")
        ax.set_title(title or "Bifactor Continuous MIRT: General vs. Group-Specific Variance (ECV)", fontweight="bold")
        ax.grid(True, axis="x", linestyle=":", alpha=0.5)
        ax.legend(loc="lower right", frameon=True)
        fig.tight_layout()

    if out_dir is not None:
        save_figure(fig, out_dir, stem, close=False)
    return fig
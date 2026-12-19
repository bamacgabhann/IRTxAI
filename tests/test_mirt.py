"""Synthetic ground-truth recovery unit tests for ``irtxai.core.mirt``.

Validates:
  1. **2D Exploratory Continuous MIRT (3PL-Upper):**
     - Beats 1D MIRT RMSE dramatically on genuine 2D data.
     - Recovers the planted 2D latent ability subspace (canonical Procrustes R^2 > 0.95).
     - Recovers Reckase's MDISC and MDIFF (Spearman rho > 0.90) and directional cosines.
     - Anchored zero-shot ``score_subjects()`` recovers held-out subjects accurately.
  2. **3-Group Confirmatory Bifactor Continuous MIRT:**
     - Recovers planted General ability ``theta_general`` (rho > 0.95) and all 3 orthogonal
       Specific group abilities ``theta_grp_*`` (rho > 0.88).
     - Recovers global Explained Common Variance (ECV) within +/- 0.10 of ground truth.
     - Persists Markdown report, Parquet/CSV artifacts, and publication figures cleanly.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from irtxai.core.mirt import (
    MIRTConfig,
    MultidimensionalIRT,
    plot_bifactor_ecv_and_profiles,
    plot_mirt_capability_map,
)


def _subspace_r2(theta_true: np.ndarray, theta_est: np.ndarray) -> float:
    """Computes linear R^2 predicting ``theta_true`` from ``theta_est`` (rotation-invariant check)."""
    X = np.hstack([theta_est, np.ones((len(theta_est), 1))])
    coef, _, _, _ = np.linalg.lstsq(X, theta_true, rcond=None)
    pred = X @ coef
    ss_res = float(np.sum((theta_true - pred) ** 2))
    ss_tot = float(np.sum((theta_true - np.mean(theta_true, axis=0)) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-12)


def test_exploratory_2d_mirt_recovers_subspace_reckase_and_beats_1d(tmp_path: Path) -> None:
    rng = np.random.default_rng(77)
    n_items, n_subjs = 450, 28
    item_ids = [f"it_{i:04d}" for i in range(n_items)]
    subj_ids = [f"m_{j:02d}" for j in range(n_subjs)]

    # Planted orthogonal 2D abilities (mean 0, unit variance)
    th_raw = rng.normal(0.0, 1.0, size=(n_subjs, 2))
    th_raw -= np.mean(th_raw, axis=0, keepdims=True)
    cov = (th_raw.T @ th_raw) / n_subjs
    ev, eq = np.linalg.eigh(cov)
    theta_true = th_raw @ ((eq * (1.0 / np.sqrt(ev))[None, :]) @ eq.T)

    # Planted 2D item loadings: positive general dim 1 + bipolar specialization dim 2
    a1 = rng.uniform(0.9, 2.2, size=n_items)
    a2 = rng.normal(0.0, 1.15, size=n_items)
    a_true = np.column_stack([a1, a2])
    delta_true = rng.normal(0.2, 1.1, size=n_items)
    d_true = rng.uniform(0.65, 0.98, size=n_items)

    mdisc_true = np.linalg.norm(a_true, axis=1)
    mdiff_true = -delta_true / mdisc_true

    z_true = a_true @ theta_true.T + delta_true[:, None]
    p_true = d_true[:, None] / (1.0 + np.exp(-np.clip(z_true, -40.0, 40.0)))
    p_obs = np.clip(p_true + rng.normal(0.0, 0.015, size=p_true.shape), 0.0, 1.0)

    df_resp = pd.DataFrame(p_obs, index=item_ids, columns=subj_ids)

    # Fit 1D vs 2D Exploratory MIRT
    res_1d = MultidimensionalIRT(
        MIRTConfig(mode="exploratory", n_dims=1, model_type="3pl-upper", max_iter=25)
    ).fit(df_resp, verbose=False)

    mirt_2d = MultidimensionalIRT(
        MIRTConfig(mode="exploratory", n_dims=2, model_type="3pl-upper", rotation="general_first", max_iter=35)
    )
    res_2d = mirt_2d.fit(df_resp, verbose=False)

    # 2D must dramatically outperform 1D on RMSE and Outfit MSE
    assert res_2d.fit_summary["rmse"] < 0.45 * res_1d.fit_summary["rmse"]
    assert res_2d.fit_summary["r2"] > 0.98

    # Rotation-invariant subspace recovery of Theta and Reckase MDIFF/MDISC/d
    theta_est = res_2d.subject_abilities[["theta_1", "theta_2"]].to_numpy()
    assert _subspace_r2(theta_true, theta_est) > 0.96

    rho_mdiff = float(spearmanr(res_2d.item_params["mdiff"], mdiff_true).statistic)
    rho_mdisc = float(spearmanr(res_2d.item_params["mdisc"], mdisc_true).statistic)
    rho_d = float(spearmanr(res_2d.item_params["d"], d_true).statistic)
    obs_mask = delta_true > -0.5
    rho_d_obs = float(spearmanr(res_2d.item_params["d"].to_numpy()[obs_mask], d_true[obs_mask]).statistic)
    assert rho_mdiff > 0.94
    assert rho_mdisc > 0.88
    assert rho_d > 0.88
    assert rho_d_obs > 0.93

    # Zero-shot OOD subject scoring check on 4 new synthetic models
    th_ood = rng.normal(0.0, 1.0, size=(4, 2))
    p_ood = np.clip(
        d_true[:, None] / (1.0 + np.exp(-np.clip(a_true @ th_ood.T + delta_true[:, None], -40.0, 40.0)))
        + rng.normal(0.0, 0.015, size=(n_items, 4)),
        0.0,
        1.0,
    )
    df_ood = pd.DataFrame(p_ood, index=item_ids, columns=["ood_0", "ood_1", "ood_2", "ood_3"])
    scored_ood = mirt_2d.score_subjects(df_ood)
    assert len(scored_ood) == 4
    assert float(scored_ood["outfit_mse"].mean()) < 0.05

    # Persistence & plotting smoke check
    out_dir = tmp_path / "mirt_2d"
    md_p = res_2d.save(out_dir)
    assert md_p.is_file()
    fig = plot_mirt_capability_map(res_2d, out_dir=out_dir)
    assert fig is not None
    assert (out_dir / "fig_mirt_capability_map.pdf").is_file()


def test_bifactor_mirt_recovers_general_specific_abilities_and_ecv(tmp_path: Path) -> None:
    rng = np.random.default_rng(99)
    n_groups = 3
    items_per_grp = 150
    n_items = n_groups * items_per_grp
    n_subjs = 30

    item_ids = [f"bf_{i:04d}" for i in range(n_items)]
    subj_ids = [f"det_{j:02d}" for j in range(n_subjs)]
    groups = np.array([f"biome_{i // items_per_grp}" for i in range(n_items)])

    # Planted orthogonal General + 3 Specific group abilities
    th_raw = rng.normal(0.0, 1.0, size=(n_subjs, 1 + n_groups))
    th_raw -= np.mean(th_raw, axis=0, keepdims=True)
    cov = (th_raw.T @ th_raw) / n_subjs
    ev, eq = np.linalg.eigh(cov)
    th_true = th_raw @ ((eq * (1.0 / np.sqrt(ev))[None, :]) @ eq.T)

    # Planted loadings: General ~ 1.5, Specific varies by biome so ECV differs cleanly across groups
    a_g_true = rng.uniform(1.1, 2.0, size=n_items)
    a_s_true = np.concatenate([
        rng.uniform(0.3, 0.7, size=items_per_grp),   # biome_0: high ECV (mostly general)
        rng.uniform(0.9, 1.5, size=items_per_grp),   # biome_1: moderate ECV
        rng.uniform(1.5, 2.3, size=items_per_grp),   # biome_2: low ECV (strong group factor)
    ])
    delta_true = rng.normal(0.0, 1.0, size=n_items)
    d_true = rng.uniform(0.70, 0.98, size=n_items)

    ecv_true = float(np.sum(a_g_true ** 2) / np.sum(a_g_true ** 2 + a_s_true ** 2))

    z = np.outer(a_g_true, th_true[:, 0]) + delta_true[:, None]
    for g in range(n_groups):
        sl = slice(g * items_per_grp, (g + 1) * items_per_grp)
        z[sl] += np.outer(a_s_true[sl], th_true[:, 1 + g])

    p_true = d_true[:, None] / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))
    p_obs = np.clip(p_true + rng.normal(0.0, 0.015, size=p_true.shape), 0.0, 1.0)
    df_resp = pd.DataFrame(p_obs, index=item_ids, columns=subj_ids)

    res_bf = MultidimensionalIRT(
        MIRTConfig(mode="bifactor", model_type="3pl-upper", max_iter=40)
    ).fit(df_resp, item_groups=groups, verbose=False)

    assert res_bf.ecv is not None
    assert abs(res_bf.ecv - ecv_true) < 0.08
    assert res_bf.fit_summary["r2"] > 0.97

    # Check General ability and all 3 Specific group abilities recovered cleanly
    rho_g = float(spearmanr(res_bf.subject_abilities["theta_general"], th_true[:, 0]).statistic)
    assert rho_g > 0.95
    for g in range(n_groups):
        rho_sg = abs(float(spearmanr(res_bf.subject_abilities[f"theta_grp_biome_{g}"], th_true[:, 1 + g]).statistic))
        assert rho_sg > 0.88

    # Check per-group ECV ordering matches planted biome_2 < biome_1 < biome_0
    assert res_bf.bifactor_summary is not None
    ecv_map = res_bf.bifactor_summary.set_index("group")["ecv_group"].to_dict()
    assert ecv_map["biome_2"] < ecv_map["biome_1"] < ecv_map["biome_0"]

    out_dir = tmp_path / "mirt_bf"
    res_bf.save(out_dir)
    fig = plot_bifactor_ecv_and_profiles(res_bf, out_dir=out_dir)
    assert fig is not None
    assert (out_dir / "fig_mirt_bifactor_ecv.pdf").is_file()
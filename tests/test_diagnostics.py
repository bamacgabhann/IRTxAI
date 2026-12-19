"""Unit tests verifying MIRT residual & DIF dimensionality audits in ``irtxai.core.diagnostics``.

Validates:
  1. Synthetic 1D 3PL-Upper data -> Horn's Parallel Analysis confirms 0 significant secondary
     axes (recommended total dims ``K* == 1``).
  2. Synthetic 2D MIRT data -> Residual SVD + Horn's PA detects >= 1 secondary axis
     (``K* >= 2``), recovers the planted secondary model abilities (``|rho| > 0.85``),
     and identifies the planted physical covariate driving Axis 2 (``|rho| > 0.70``).
  3. Multi-model Equated DIF SVD + publication biplot rendering.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from irtxai.core.cirt import continuous_logistic_4pl
from irtxai.core.diagnostics import (
    audit_dif_dimensionality,
    audit_residual_dimensionality,
    plot_dimensionality_audit,
)


def test_residual_audit_confirms_unidimensionality_on_1d_data() -> None:
    rng = np.random.default_rng(101)
    n_items, n_subjs = 600, 16
    item_ids = [f"item_{i:04d}" for i in range(n_items)]
    subj_ids = [f"m_{j:02d}" for j in range(n_subjs)]

    theta = np.linspace(-2.0, 2.0, n_subjs)
    a = rng.uniform(1.0, 2.4, size=n_items)
    b = rng.normal(0.0, 1.0, size=n_items)
    c = np.zeros(n_items)
    d = rng.uniform(0.65, 0.98, size=n_items)

    p_true = continuous_logistic_4pl(theta[None, :], a[:, None], b[:, None], c[:, None], d[:, None])
    # Unbiased Beta noise strictly inside (0, 1) with E[P_obs] == p_true and zero secondary structure
    p_clip = np.clip(p_true, 1e-3, 1.0 - 1e-3)
    kappa = 80.0
    p_obs = rng.beta(kappa * p_clip, kappa * (1.0 - p_clip))

    df_resp = pd.DataFrame(p_obs, index=item_ids, columns=subj_ids)
    df_items = pd.DataFrame({"item_id": item_ids, "a": a, "b": b, "c": c, "d": d})
    df_subjs = pd.DataFrame({"subject_id": subj_ids, "theta": theta})

    res = audit_residual_dimensionality(
        df_resp,
        item_params_df=df_items,
        subject_evals_df=df_subjs,
        n_permutations=25,
        random_state=42,
    )
    assert res.n_significant_axes == 0
    assert res.recommended_total_dims == 1
    assert res.q3_mean_abs_corr < 0.08


def test_residual_audit_detects_planted_2d_mirt_and_physical_driver(tmp_path: Path) -> None:
    rng = np.random.default_rng(202)
    n_items, n_subjs = 800, 20
    item_ids = [f"item_{i:04d}" for i in range(n_items)]
    subj_ids = [f"model_{j:02d}" for j in range(n_subjs)]

    # Planted 2D orthogonal abilities: Dim 1 = general ability, Dim 2 = spatial/spectral specialization
    theta1 = np.linspace(-1.8, 1.8, n_subjs)
    theta2 = rng.normal(0.0, 1.0, size=n_subjs)
    theta2 = theta2 - (np.dot(theta2, theta1) / np.dot(theta1, theta1)) * theta1
    theta2 = theta2 / np.std(theta2)

    # Planted physical covariate driving secondary discrimination a2
    phys_driver = rng.normal(0.0, 1.0, size=n_items)
    phys_noise = rng.normal(0.0, 1.0, size=n_items)

    a1 = rng.uniform(1.1, 2.2, size=n_items)
    a2 = 1.2 * phys_driver + rng.normal(0.0, 0.25, size=n_items)
    b1 = rng.normal(0.0, 0.9, size=n_items)
    d = rng.uniform(0.75, 0.98, size=n_items)

    logits_2d = a1[:, None] * (theta1[None, :] - b1[:, None]) + a2[:, None] * theta2[None, :]
    p_2d = d[:, None] / (1.0 + np.exp(-np.clip(logits_2d, -40.0, 40.0)))
    p_obs = np.clip(p_2d + rng.normal(0.0, 0.02, size=p_2d.shape), 0.0, 1.0)

    df_resp = pd.DataFrame(p_obs, index=item_ids, columns=subj_ids)
    # 1D unidimensional model misses the a2 * theta2 term completely
    df_items_1d = pd.DataFrame({"item_id": item_ids, "a": a1, "b": b1, "c": np.zeros(n_items), "d": d})
    df_subjs_1d = pd.DataFrame({
        "subject_id": subj_ids,
        "theta": theta1,
        "paradigm": ["ParadigmA" if t > 0 else "ParadigmB" for t in theta2],
    })
    df_chars = pd.DataFrame({
        "item_id": item_ids,
        "planted_driver": phys_driver,
        "irrelevant_noise": phys_noise,
        "supercat": ["GroupPos" if x > 0 else "GroupNeg" for x in phys_driver],
    })

    res = audit_residual_dimensionality(
        df_resp,
        item_params_df=df_items_1d,
        subject_evals_df=df_subjs_1d,
        characteristics_df=df_chars,
        item_group_col="supercat",
        n_permutations=25,
        random_state=42,
    )

    assert res.n_significant_axes >= 1
    assert res.recommended_total_dims >= 2

    # Recovered Axis 1 model loadings must recover planted theta2
    rho_theta2 = abs(float(spearmanr(res.subject_loadings["axis_1"], theta2).statistic))
    assert rho_theta2 > 0.90

    # Recovered Axis 1 item scores must strongly correlate with planted_driver (not irrelevant_noise)
    assert res.feature_correlations is not None
    fc_map = res.feature_correlations.set_index("feature")["axis_1"].to_dict()
    assert abs(fc_map["planted_driver"]) > 0.75
    assert abs(fc_map["irrelevant_noise"]) < 0.15

    # Persistence + plotting smoke check
    out_dir = tmp_path / "mirt_audit"
    md_path = res.save(out_dir)
    assert md_path.is_file()
    fig = plot_dimensionality_audit(res, title="Synthetic 2D MIRT Audit", out_dir=out_dir)
    assert fig is not None
    assert (out_dir / "fig_mirt_dimensionality_audit.pdf").is_file()


def test_dif_dimensionality_recovers_two_specialization_axes() -> None:
    rng = np.random.default_rng(303)
    n_items, n_models = 700, 12
    item_ids = [f"it_{i:04d}" for i in range(n_items)]
    models = [f"M{j:02d}" for j in range(n_models)]

    f1 = rng.normal(0.0, 1.0, size=n_items)
    f2 = rng.normal(0.0, 1.0, size=n_items)
    w1 = np.array([-1.2, -1.0, -0.8, -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 0.8, 1.0, 1.2])
    w2 = np.array([1.0, -1.0, 0.9, -0.9, 0.8, -0.8, 0.7, -0.7, 0.6, -0.6, 0.5, -0.5])

    dif_mat = f1[:, None] * w1[None, :] + 0.65 * f2[:, None] * w2[None, :] + rng.normal(0.0, 0.25, size=(n_items, n_models))
    dif_mat -= np.mean(dif_mat, axis=1, keepdims=True)
    df_dif = pd.DataFrame(dif_mat, index=item_ids, columns=models)
    df_chars = pd.DataFrame({"item_id": item_ids, "spectral_axis": f1, "spatial_axis": f2})

    res = audit_dif_dimensionality(df_dif, characteristics_df=df_chars, n_permutations=25, random_state=42)
    assert res.n_significant_axes == 2
    assert res.recommended_total_dims == 3
    assert res.feature_correlations is not None
    top_f1 = abs(float(res.feature_correlations.set_index("feature").loc["spectral_axis", "axis_1"]))
    top_f2 = abs(float(res.feature_correlations.set_index("feature").loc["spatial_axis", "axis_2"]))
    assert top_f1 > 0.80
    assert top_f2 > 0.70
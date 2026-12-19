"""Fast, self-contained CPU unit & integration tests for ``irtxai`` v0.2.0 core modules.

Validates:
  1. Pydantic v2 schema validation, typo rejection, env expansion, YAML round-trip,
     and RegimeCondition / RegimeBinSpec boolean predicates.
  2. Logit-SDT Epistemic Discount (`terminal`, `min-active`, `causal`, `none`), confirming
     `min-active` penalizes late-epoch FP creep and exact zeros remain preserved.
  3. ContinuousIRT in BOTH `longitudinal` (4PL + 3PL-Upper + anchored scoring) and
     `cross-sectional` (model zoo without epochs) modes via synthetic parameter recovery.
  4. Mean-Sigma scale equating, Equated DIF, family aggregation, and 3-Layer Explanatory
     IRT (Spearman, collinearity pruning, CV-RF bathtub recovery, Friedman/Wilcoxon DIF).
  5. End-to-end ``IRTStudy.from_yaml`` execution and artifact persistence.

Run with:
    uv run pytest -q
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from scipy.stats import spearmanr

import irtxai
from irtxai.core.cirt import (
    ContinuousIRT,
    compute_fisher_item_information,
    compute_peak_fisher_information,
    continuous_logistic_4pl,
)
from irtxai.core.discount import apply_epistemic_discount, compute_csr_and_delta
from irtxai.core.equating import equate_item_banks
from irtxai.eirt.engine import ExplanatoryIRT
from irtxai.schemas import (
    CIRTConfig,
    DiscountConfig,
    EIRTConfig,
    FeatureSchema,
    FeatureSpec,
    RegimeBinSpec,
    RegimeCondition,
    RegimeDimensionSpec,
    StudyConfig,
)
from irtxai.study import IRTStudy, get_schema, register_schema


# =============================================================================
# SYNTHETIC DATA FIXTURE BUILDERS
# =============================================================================
def _build_synthetic_schema() -> FeatureSchema:
    return FeatureSchema(
        name="synthetic_vision_test",
        domain="synthetic",
        id_col="item_id",
        split_col="split",
        features=[
            FeatureSpec(name="size", label="Target Size", group="geometry"),
            FeatureSpec(name="size_dup", label="Duplicate Size (Collinear)", group="geometry"),
            FeatureSpec(name="contrast", label="Contrast", group="radiometrics"),
            FeatureSpec(name="crowding", label="Crowding", group="context"),
            FeatureSpec(name="is_coastal", label="Coastal Scene", group="context", is_binary=True),
            FeatureSpec(name="nnd_px", label="Nearest Neighbor (px)", group="context", positive_only=True, include_layer2=False),
        ],
        regimes=[
            RegimeDimensionSpec(
                name="Target Scale",
                min_bin_count=10,
                bins=[
                    RegimeBinSpec(label="Small (<0.33)", all_of=[RegimeCondition(column="size", op="lt", value=0.33)]),
                    RegimeBinSpec(
                        label="Medium (0.33-0.67)",
                        all_of=[RegimeCondition(column="size", op="between", value=0.33, value_hi=0.67)],
                    ),
                    RegimeBinSpec(label="Large (>=0.67)", all_of=[RegimeCondition(column="size", op="ge", value=0.67)]),
                ],
            ),
            RegimeDimensionSpec(
                name="Scene Context",
                min_bin_count=10,
                bins=[
                    RegimeBinSpec(label="Offshore", all_of=[RegimeCondition(column="is_coastal", op="eq", value=0)]),
                    RegimeBinSpec(label="Coastal", all_of=[RegimeCondition(column="is_coastal", op="eq", value=1)]),
                ],
            ),
        ],
    )


def _generate_synthetic_longitudinal_dataset(
    n_items: int = 160,
    n_epochs: int = 24,
    seed: int = 7,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]:
    """Generates a 3-model synthetic longitudinal dataset with planted physics & DIF."""
    rng = np.random.default_rng(seed)
    item_ids = [f"item_{i:04d}" for i in range(n_items)]

    # Planted physical covariates (U-shaped bathtub on `size` + linear contrast + coastal penalty)
    size = rng.uniform(0.05, 1.0, size=n_items)
    contrast = rng.uniform(0.5, 5.0, size=n_items)
    crowding = rng.exponential(scale=1.0, size=n_items)
    is_coastal = (rng.uniform(0.0, 1.0, size=n_items) < 0.35).astype(int)
    nnd_px = np.where(crowding < 0.15, -1.0, 100.0 / (crowding + 0.5))

    df_chars = pd.DataFrame({
        "item_id": item_ids,
        "split": ["test"] * n_items,
        "size": size,
        "size_dup": size * 2.0 + 0.001,  # Perfect collinear twin -> must be pruned by Layer 2
        "contrast": contrast,
        "crowding": crowding,
        "is_coastal": is_coastal,
        "nnd_px": nnd_px,
    })

    # True consensus difficulty b_true driven strongly by U-shaped size bathtub + contrast + coastal
    b_true = (
        3.2 * ((size - 0.52) ** 2)
        - 0.35 * contrast
        + 0.25 * crowding
        + 0.45 * is_coastal
    )
    b_true = (b_true - b_true.mean()) / b_true.std()
    a_true = rng.uniform(1.2, 2.8, size=n_items)
    # Continuous ceiling spread across items so d_true is identifiable on converged & mid items
    d_true = np.clip(rng.uniform(0.55, 0.96, size=n_items) - 0.08 * np.maximum(b_true, 0.0), 0.35, 0.97)

    # 3 models with planted DIF on `Small` targets (Model_A strong: -0.65; Model_C weak: +0.65)
    models = ["ModelA", "ModelB", "ModelC"]
    small_mask = size < 0.33
    dif_shifts = {
        "ModelA": np.where(small_mask, -0.65, 0.18),
        "ModelB": np.zeros(n_items),
        "ModelC": np.where(small_mask, +0.65, -0.18),
    }

    theta_true = np.linspace(-2.5, 3.5, n_epochs)
    resp_cols: dict[str, np.ndarray] = {}
    subj_rows: list[dict[str, object]] = []

    for m_name in models:
        b_m = b_true + dif_shifts[m_name]
        probs = continuous_logistic_4pl(theta_true[None, :], a_true[:, None], b_m[:, None], 0.0, d_true[:, None])
        probs = np.clip(probs + rng.normal(0.0, 0.015, size=probs.shape), 0.0, 1.0)
        for ep in range(n_epochs):
            sid = f"{m_name}_SYN_epoch{ep}"
            resp_cols[sid] = probs[:, ep].astype(np.float32)
            # Planted early-epoch FP burst decaying cleanly to a low clean floor
            fp_e = 18.0 * np.exp(-ep / 3.0) + 2.0
            subj_rows.append({"subject_id": sid, "model_name": m_name, "epoch": ep, "fp_energy": float(fp_e)})

    responses_df = pd.DataFrame(resp_cols, index=item_ids)
    responses_df.index.name = "item_id"
    items_meta = pd.DataFrame({"item_id": item_ids, "split": ["test"] * n_items})
    subjects_meta = pd.DataFrame(subj_rows)

    truth = {"b_true": b_true, "d_true": d_true, "theta_true": theta_true}
    return responses_df, items_meta, subjects_meta, df_chars, truth


# =============================================================================
# 1. SCHEMAS & PYDANTIC V2 VALIDATION TESTS
# =============================================================================
def test_schema_validation_and_yaml_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Strict extra="forbid" must catch silent YAML/kwarg typos immediately
    with pytest.raises(ValidationError):
        CIRTConfig(model_typ="4pl")  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        DiscountConfig(gamma=-0.5)

    # Environment variable expansion in YAML
    monkeypatch.setenv("IRTXAI_TEST_ROOT", str(tmp_path))
    study_yaml = tmp_path / "study.yaml"
    study_yaml.write_text(
        "study_name: env_test\n"
        "responses_path: ${IRTXAI_TEST_ROOT}/resp.feather\n"
        "output_dir: ${IRTXAI_TEST_ROOT}/out\n"
        "cirt:\n"
        "  model_type: 3pl-upper\n"
        "  workers: 1\n",
        encoding="utf-8",
    )
    cfg = StudyConfig.from_yaml(study_yaml)
    assert cfg.responses_path == tmp_path / "resp.feather"
    assert cfg.cirt.model_type == "3pl-upper"

    # FeatureSchema YAML round-trip and condition evaluation
    schema = _build_synthetic_schema()
    schema_path = tmp_path / "schema.yaml"
    schema.to_yaml(schema_path)
    reloaded = FeatureSchema.from_yaml(schema_path)
    assert reloaded.layer1_features() == schema.layer1_features()
    assert reloaded.binary_features() == {"is_coastal"}
    assert reloaded.positive_only_features() == {"nnd_px"}

    df_tiny = pd.DataFrame({"size": [0.1, 0.5, 0.9, np.nan], "is_coastal": [0, 1, 1, 0]})
    small_mask = reloaded.regimes[0].bins[0].evaluate(df_tiny)
    assert small_mask.tolist() == [True, False, False, False]


# =============================================================================
# 2. LOGIT-SDT EPISTEMIC DISCOUNT TESTS
# =============================================================================
def test_epistemic_discount_modes_and_late_fp_detection() -> None:
    # Simulated trajectory where FP energy spikes early AND creeps back up late (like YOLO26n on OSSDD)
    tp = np.array([10.0, 50.0, 90.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0])
    fp = np.array([60.0, 20.0, 6.0, 5.0, 5.0, 5.0, 10.0, 12.0, 14.0, 15.0])

    _, csr_term, delta_term = compute_csr_and_delta(tp, fp, DiscountConfig(baseline="terminal"))
    _, csr_min, delta_min = compute_csr_and_delta(tp, fp, DiscountConfig(baseline="min-active"))
    _, csr_causal, delta_causal = compute_csr_and_delta(tp, fp, DiscountConfig(baseline="causal", causal_csr0=0.05))

    # min-active anchors near the clean ~0.05 floor and strongly penalizes the late FP surge
    assert csr_min < csr_term
    assert delta_min[-1] > 0.8
    assert delta_causal[-1] > 0.8
    assert delta_min[0] > delta_min[4]

    # Exact zero preservation & pass-through mode
    resp_df = pd.DataFrame(
        {"m_ep0": [0.0, 0.5, 0.9], "m_ep1": [0.0, 0.7, 0.95]},
        index=["i0", "i1", "i2"],
    )
    res_disc = apply_epistemic_discount(
        resp_df,
        fp_energy_by_subject={"m_ep0": 10.0, "m_ep1": 0.1},
        config=DiscountConfig(baseline="causal", causal_csr0=0.05),
    )
    assert res_disc.discounted_responses.loc["i0", "m_ep0"] == 0.0
    assert res_disc.discounted_responses.loc["i1", "m_ep0"] < 0.5

    res_none = apply_epistemic_discount(resp_df, config=DiscountConfig(method="none"))
    np.testing.assert_allclose(res_none.discounted_responses.to_numpy(), resp_df.to_numpy(), atol=1e-6)


# =============================================================================
# 3. CONTINUOUS IRT: LONGITUDINAL (3PL-UPPER & ANCHORED) + CROSS-SECTIONAL ZOO
# =============================================================================
def test_continuous_irt_longitudinal_and_anchored_scoring() -> None:
    responses_df, items_meta, subjects_meta, _, truth = _generate_synthetic_longitudinal_dataset(
        n_items=120, n_epochs=20, seed=11
    )
    cirt = ContinuousIRT(CIRTConfig(pool_mode="longitudinal", model_type="3pl-upper", workers=1, n_em_rounds=1))
    res = cirt.fit(responses_df, subjects_meta=subjects_meta, items_meta=items_meta, verbose=False)

    # 3PL-Upper must enforce c_i == 0 everywhere
    for grp, df_p in res.item_params.items():
        assert np.allclose(df_p["c"].to_numpy(), 0.0)
        assert float(spearmanr(df_p["d"], truth["d_true"]).statistic) > 0.85

    # Ability trajectory monotonicity & consensus difficulty recovery
    ev_b = res.subject_evals[res.subject_evals["group"] == "ModelB"].sort_values("epoch")
    assert float(spearmanr(ev_b["theta"], truth["theta_true"]).statistic) > 0.97
    assert float(spearmanr(res.consensus_items["consensus_b_equated"], truth["b_true"]).statistic) > 0.90

    # Peak Fisher must match exact Fisher evaluated at theta = b_i
    df_mb = res.item_params["ModelB"]
    a_v = df_mb["a"].to_numpy()
    b_v = df_mb["b"].to_numpy()
    c_v = df_mb["c"].to_numpy()
    d_v = df_mb["d"].to_numpy()
    peak_closed = compute_peak_fisher_information(a_v, c_v, d_v)
    at_b = np.array([compute_fisher_item_information(b_v[i], a_v[i : i + 1], b_v[i : i + 1], c_v[i : i + 1], d_v[i : i + 1])[0] for i in range(10)])
    np.testing.assert_allclose(peak_closed[:10], at_b, rtol=1e-4, atol=1e-5)

    # Anchored scoring: a +0.8-logit boost in the informative mid-curve window must score clearly higher
    mid_eps = (9, 10, 11)
    boosted_probs = continuous_logistic_4pl(
        (truth["theta_true"][list(mid_eps)] + 0.8)[None, :],
        np.full((120, 1), 1.8),
        truth["b_true"][:, None],
        0.0,
        truth["d_true"][:, None],
    )
    df_new = pd.DataFrame(boosted_probs, index=responses_df.index, columns=["boost_0", "boost_1", "boost_2"])
    df_base_mid = responses_df[[f"ModelB_SYN_epoch{e}" for e in mid_eps]]

    sc_base = cirt.score_anchored(df_base_mid, res, anchor_group="ModelB")
    sc_boost = cirt.score_anchored(df_new, res, anchor_group="ModelB")
    assert float(sc_boost["theta"].mean()) > float(sc_base["theta"].mean()) + 0.25


def test_continuous_irt_cross_sectional_model_zoo() -> None:
    rng = np.random.default_rng(123)
    n_items, n_models = 100, 24
    theta_zoo = np.linspace(-2.0, 2.0, n_models)
    b_true = rng.normal(0.0, 1.0, size=n_items)
    a_true = rng.uniform(1.0, 2.5, size=n_items)
    c_true = rng.uniform(0.0, 0.15, size=n_items)
    d_true = rng.uniform(0.65, 0.98, size=n_items)

    probs = continuous_logistic_4pl(theta_zoo[None, :], a_true[:, None], b_true[:, None], c_true[:, None], d_true[:, None])
    probs = np.clip(probs + rng.normal(0.0, 0.015, size=probs.shape), 0.0, 1.0)
    zoo_df = pd.DataFrame(
        probs.astype(np.float32),
        index=[f"obj_{i:03d}" for i in range(n_items)],
        columns=[f"detector_{m:02d}" for m in range(n_models)],
    )

    cirt_zoo = ContinuousIRT(CIRTConfig(pool_mode="cross-sectional", model_type="4pl", workers=1))
    res_zoo = cirt_zoo.fit(zoo_df, verbose=False)

    assert len(res_zoo.item_params) == 1
    assert float(spearmanr(res_zoo.subject_evals["theta"], theta_zoo).statistic) > 0.98
    assert float(spearmanr(res_zoo.consensus_items["consensus_b_equated"], b_true).statistic) > 0.90


# =============================================================================
# 4. MEAN-SIGMA EQUATING & 3-LAYER EXPLANATORY IRT TESTS
# =============================================================================
def test_equating_and_3layer_eirt_recover_planted_physics_and_dif(tmp_path: Path) -> None:
    responses_df, items_meta, subjects_meta, df_chars, _ = _generate_synthetic_longitudinal_dataset(
        n_items=180, n_epochs=22, seed=42
    )
    schema = _build_synthetic_schema()

    cirt = ContinuousIRT(CIRTConfig(pool_mode="longitudinal", model_type="3pl-upper", workers=1))
    cirt_res = cirt.fit(responses_df, subjects_meta=subjects_meta, items_meta=items_meta, verbose=False)

    eq_res = equate_item_banks(
        cirt_res,
        group_to_family={"ModelA": "Fam1", "ModelB": "Fam1", "ModelC": "Fam2"},
    )
    # Exact Mean-Sigma standardization check & zero-sum Equated DIF check
    np.testing.assert_allclose(eq_res.b_equated.mean(axis=0).to_numpy(), 0.0, atol=1e-6)
    np.testing.assert_allclose(eq_res.b_equated.std(axis=0, ddof=1).to_numpy(), 1.0, atol=1e-6)
    np.testing.assert_allclose(eq_res.equated_dif.mean(axis=1).to_numpy(), 0.0, atol=1e-6)
    assert eq_res.family_dif is not None and list(eq_res.family_dif.columns) == ["Fam1", "Fam2"]

    eirt = ExplanatoryIRT(
        schema=schema,
        config=EIRTConfig(n_cv_folds=3, rf_n_estimators=100, perm_n_repeats=5, n_jobs=1),
    )
    eirt_res = eirt.fit(eq_res, df_chars)

    # Collinear twin `size_dup` must be pruned automatically
    pruned_names = {p[0] for p in eirt_res.pruned_features}
    assert "size_dup" in pruned_names
    assert "size_dup" not in eirt_res.layer2_features_used

    # Layer 2 non-monotonic RF must explain strong variance despite U-shaped bathtub on `size`
    assert eirt_res.cv_r2 > 0.55
    assert eirt_res.layer2_importance.iloc[0]["feature"] in {"size", "contrast"}

    # Layer 3 must cleanly detect the planted DIF on `Small (<0.33)`: ModelA best, ModelC worst!
    small_row = eirt_res.layer3_regime_dif[eirt_res.layer3_regime_dif["regime_bin"] == "Small (<0.33)"].iloc[0]
    assert small_row["best_group"] == "ModelA"
    assert small_row["worst_group"] == "ModelC"
    assert float(small_row["ModelA"]) < -0.25
    assert float(small_row["ModelC"]) > 0.25
    assert "**" in str(small_row["omnibus_p"])

    # Markdown report & disk save smoke test
    eirt_res.save(tmp_path / "eirt_out")
    assert (tmp_path / "eirt_out" / "eirt_report.md").is_file()
    assert (tmp_path / "eirt_out" / "eirt_layer3_regime_dif.csv").is_file()

    # Verify spatially disjoint GroupKFold (`cv_group_col`) runs cleanly without leakage
    df_chars_grp = df_chars.copy()
    df_chars_grp["scene_tile"] = [f"tile_{i // 10:02d}" for i in range(len(df_chars_grp))]
    eirt_grp = ExplanatoryIRT(
        schema,
        EIRTConfig(n_cv_folds=4, cv_group_col="scene_tile", rf_n_estimators=80, perm_n_repeats=3, n_jobs=1),
    ).fit(cirt_res, df_chars_grp, eval_split="test")
    assert "GroupKFold" in eirt_grp.cv_strategy
    assert eirt_grp.cv_r2 > 0.35

# =============================================================================
# 5. LAYER-3 `IRTStudy` FACADE & LAZY TOP-LEVEL IMPORT TEST
# =============================================================================
def test_irt_study_end_to_end_from_yaml(tmp_path: Path) -> None:
    assert hasattr(irtxai, "__version__")
    assert irtxai.ContinuousIRT is ContinuousIRT

    responses_df, items_meta, subjects_meta, df_chars, _ = _generate_synthetic_longitudinal_dataset(
        n_items=90, n_epochs=15, seed=99
    )
    schema = _build_synthetic_schema()
    register_schema(schema, name="pytest_syn_schema", overwrite=True)
    assert get_schema("pytest_syn_schema").name == schema.name

    # Save wide response table (with metadata columns attached, matching real Feather layout)
    wide_with_meta = pd.concat([items_meta.set_index("item_id"), responses_df], axis=1).reset_index()
    resp_p = tmp_path / "responses.feather"
    chars_p = tmp_path / "chars.feather"
    subj_p = tmp_path / "subjects.csv"
    wide_with_meta.to_feather(resp_p)
    df_chars.to_feather(chars_p)
    subjects_meta.to_csv(subj_p, index=False)

    cfg = StudyConfig(
        study_name="pytest_e2e_study",
        responses_path=resp_p,
        characteristics_path=chars_p,
        subjects_meta_path=subj_p,
        output_dir=tmp_path / "study_out",
        eval_split="test",
        schema_name="pytest_syn_schema",
        discount=DiscountConfig(baseline="min-active"),
        cirt=CIRTConfig(pool_mode="longitudinal", model_type="3pl-upper", workers=1),
        eirt=EIRTConfig(n_cv_folds=3, rf_n_estimators=80, perm_n_repeats=3, n_jobs=1),
    )
    yaml_p = cfg.to_yaml(tmp_path / "study.yaml")

    study = IRTStudy.from_yaml(yaml_p)
    disc_res, cirt_res, eirt_res = study.run_all(verbose=False)

    assert disc_res is not None
    assert cirt_res is not None
    assert eirt_res is not None
    assert (tmp_path / "study_out" / "discount" / "discount_summary.csv").is_file()
    assert (tmp_path / "study_out" / "cirt" / "consensus_items.parquet").is_file()
    assert (tmp_path / "study_out" / "eirt" / "eirt_report.md").is_file()


# =============================================================================
# 6. BUILT-IN DOMAIN SCHEMAS (SAR, OPTICAL, MULTISPECTRAL) & VIZ SMOKE TESTS
# =============================================================================
def test_builtin_domain_schemas_and_viz_helpers(tmp_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import irtxai.domains as domains
    from irtxai.study import list_schemas
    from irtxai.viz import (
        plot_eirt_layer1_heatmap,
        plot_eirt_layer2_importance,
        plot_eirt_layer3_dif_heatmap,
        plot_eirt_pdp_ice,
        plot_learning_dynamics,
        plot_wright_map_and_information,
    )

    # All 5 built-in schemas must validate cleanly, register by alias, and round-trip YAML
    registered = set(list_schemas())
    for expected in ("sar_single_pol", "ossdd_dual_pol", "coco_person", "coco_object_zoo", "hls_burn_scars"):
        assert expected in registered

    for schema_obj in (
        domains.SAR_SINGLE_POL_SCHEMA,
        domains.OSSDD_DUAL_POL_SCHEMA,
        domains.COCO_PERSON_SCHEMA,
        domains.COCO_OBJECT_ZOO_SCHEMA,
        domains.HLS_BURN_SCARS_SCHEMA,
    ):
        yml = schema_obj.to_yaml(tmp_path / f"{schema_obj.name}.yaml")
        reloaded = FeatureSchema.from_yaml(yml)
        assert reloaded.name == schema_obj.name
        assert len(reloaded.layer1_features()) >= 10
        assert len(reloaded.regimes) >= 5

    # End-to-end rendering smoke test for all 6 domain-agnostic plotting helpers
    responses_df, items_meta, subjects_meta, df_chars, _ = _generate_synthetic_longitudinal_dataset(
        n_items=100, n_epochs=14, seed=21
    )
    syn_schema = _build_synthetic_schema()
    cirt_res = ContinuousIRT(CIRTConfig(pool_mode="longitudinal", model_type="3pl-upper", workers=1)).fit(
        responses_df, subjects_meta=subjects_meta, items_meta=items_meta, verbose=False
    )
    eirt_res = ExplanatoryIRT(
        schema=syn_schema, config=EIRTConfig(n_cv_folds=3, rf_n_estimators=60, perm_n_repeats=3, n_jobs=1)
    ).fit(cirt_res, df_chars)

    fig_dir = tmp_path / "figs"
    for fig in (
        plot_learning_dynamics(cirt_res, out_dir=fig_dir),
        plot_wright_map_and_information(cirt_res, out_dir=fig_dir),
        plot_eirt_layer1_heatmap(eirt_res, out_dir=fig_dir),
        plot_eirt_layer2_importance(eirt_res, out_dir=fig_dir),
        plot_eirt_pdp_ice(eirt_res, top_k=3, n_cols=3, out_dir=fig_dir),
        plot_eirt_layer3_dif_heatmap(eirt_res, out_dir=fig_dir),
    ):
        plt.close(fig)

    for stem in (
        "fig_cirt_learning_dynamics",
        "fig_cirt_wright_map_and_info",
        "fig_eirt_layer1_correlations",
        "fig_eirt_layer2_importance",
        "fig_eirt_consensus_pdp_ice",
        "fig_eirt_layer3_regime_dif",
    ):
        assert (fig_dir / f"{stem}.png").is_file()
        assert (fig_dir / f"{stem}.pdf").is_file()
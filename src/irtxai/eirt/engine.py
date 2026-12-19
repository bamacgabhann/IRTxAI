"""Domain-agnostic 3-Layer Explanatory Item Response Theory (EIRT) engine for ``irtxai``.

Driven strictly by a declarative :class:`irtxai.schemas.FeatureSchema` and
:class:`irtxai.schemas.EIRTConfig` — zero hardcoded SAR, optical, or multispectral
column names — so the identical statistical engine runs unchanged on:
  - Single-pol & dual-pol SAR ship detection (SSDD, HRSID, OSSDD)
  - Optical RGB object detection (MS COCO ``person``, COCO 80-Class Model Zoo)
  - Multispectral semantic segmentation (HLS Burn Scars, CEMS-HLS, Alaska wildfires)
  - Any external user benchmark with tabular item covariates

Layers Implemented:
  - **Layer 1 (Monotonic Feature Acquisition Profiles):**
    Spearman rank correlations (``rho``, ``p``-values, significance stars) between every
    registered covariate and the 5 equated 4PL parameters ``(b, a, c, d, dif_b_std)``.
  - **Layer 2 (Non-Monotonic Multivariate Explanatory Model):**
    Automatic collinearity pruning + K-Fold Cross-Validated Random Forest predicting
    consensus difficulty (``cv_r2``, ``oob_r2``, out-of-fold permutation importance mean
    +/- SD, impurity importance, plus retained full-fit RF for PDP/ICE visualization).
  - **Layer 3 (Regime-Stratified Equated DIF & Difficulty Profiles):**
    Evaluates every :class:`RegimeDimensionSpec` in ``schema.regimes`` on the unseen
    evaluation items. With >= 2 model/family groups, runs paired omnibus testing
    (Friedman for >= 3 groups; paired Wilcoxon for 2 groups) plus per-cell two-sided
    Wilcoxon signed-rank tests vs. zero consensus bias. With 1 pooled cross-sectional
    group, still reports full per-regime difficulty & ceiling profiles cleanly.

Compatible with Python >= 3.10.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, spearmanr, wilcoxon
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, KFold

from irtxai.core.cirt import CIRTResult
from irtxai.core.equating import EquatingResult, equate_item_banks
from irtxai.schemas import EIRTConfig, FeatureSchema


IRT_LAYER1_TARGETS: tuple[str, ...] = (
    "consensus_b_equated",
    "consensus_a_equated",
    "consensus_c",
    "consensus_d",
    "dif_b_std",
)


def _format_stars(pval: float) -> str:
    if not np.isfinite(pval):
        return ""
    if pval < 0.001:
        return "**"
    if pval < 0.05:
        return "*"
    return ""


def _safe_wilcoxon_vs_zero(values: np.ndarray) -> float:
    """Two-sided Wilcoxon signed-rank test against 0.0, safely handling constant/zero arrays."""
    clean = np.asarray(values, dtype=np.float64)
    clean = clean[np.isfinite(clean)]
    if len(clean) < 5 or np.all(np.isclose(clean, 0.0, atol=1e-12)):
        return 1.0
    try:
        _, pval = wilcoxon(clean, alternative="two-sided")
        return float(pval) if np.isfinite(pval) else 1.0
    except ValueError:
        return 1.0


@dataclass
class EIRTResult:
    """Typed result container returned by :meth:`ExplanatoryIRT.fit`."""

    schema: FeatureSchema
    config: EIRTConfig
    equating: EquatingResult
    merged_items: pd.DataFrame
    # Layer 1 outputs
    layer1_correlations: pd.DataFrame
    layer1_rho: pd.DataFrame
    layer1_pvals: pd.DataFrame
    # Layer 2 outputs
    layer2_importance: pd.DataFrame
    cv_r2: float
    oob_r2: float
    n_layer2_items: int
    layer2_features_used: list[str]
    cv_strategy: str = "KFold"
    pruned_features: list[tuple[str, str, float]] = field(default_factory=list)
    rf_model: RandomForestRegressor | None = None
    # Layer 3 outputs
    layer3_regime_dif: pd.DataFrame = field(default_factory=pd.DataFrame)
    layer3_regime_pvals: pd.DataFrame = field(default_factory=pd.DataFrame)
    layer3_dif_columns: list[str] = field(default_factory=list)

    def to_markdown(self, path: str | Path | None = None, *, title: str | None = None) -> str:
        """Formats all three EIRT layers into a clean, publication-ready Markdown report."""
        hdr = title or f"Explanatory IRT Report — `{self.schema.name}`"
        rel = self.equating.reliability_summary
        n_groups = int(rel.get("n_groups", len(self.equating.groups)))

        lines: list[str] = [
            f"# {hdr}",
            (
                f"*Domain: `{self.schema.domain}` | Evaluated Items: $n = {len(self.merged_items):,}$ | "
                f"Equated Groups: {n_groups} (`{', '.join(self.equating.groups)}`)*"
            ),
            "",
        ]

        if n_groups >= 2 and np.isfinite(rel.get("median_rho", np.nan)):
            lines.append(
                f"**Cross-Group Difficulty Reliability (Pairwise Spearman $\\rho$):** "
                f"median = `{rel['median_rho']:.4f}` (min = `{rel['min_rho']:.4f}`, max = `{rel['max_rho']:.4f}`)"
            )
            lines.append("")

        lines.extend([
            "## 1. Equated Item Parameter Distributions",
            self.equating.scale_params.to_markdown(index=False),
            "",
        ])

        if not self.layer1_correlations.empty:
            lines.extend([
                "## 2. Layer 1 — Spearman Rank Correlations vs. Equated 4PL Parameters",
                "*Note: `*` $p < 0.05$, `**` $p < 0.001$.*",
                self.layer1_correlations.to_markdown(index=False),
                "",
            ])

        if not self.layer2_importance.empty:
            lines.extend([
                "## 3. Layer 2 — Non-Monotonic Consensus Random Forest & Out-of-Fold Permutation Importance",
                (
                    f"*{self.cv_strategy} CV $R^2 = {self.cv_r2:.4f}$ "
                    f"({100.0 * self.cv_r2:.1f}% variance explained) | "
                    f"OOB $R^2 = {self.oob_r2:.4f}$ | "
                    f"$n = {self.n_layer2_items:,}$ items | "
                    f"{len(self.layer2_features_used)} orthogonal covariates.*"
                ),
                self.layer2_importance.to_markdown(index=False),
                "",
            ])
            if self.pruned_features:
                pruned_str = ", ".join(
                    f"`{f}` (|$\\rho$|={abs(r):.3f} with `{kept}`)" for f, kept, r in self.pruned_features
                )
                lines.append(f"*Collinearity-pruned features (|$\\rho$| $\\ge$ {self.config.collinearity_rho_max}):* {pruned_str}")
                lines.append("")

        if not self.layer3_regime_dif.empty:
            lines.extend([
                "## 4. Layer 3 — Regime-Stratified Equated DIF & Difficulty Profiles",
                "*Negative DIF values indicate relative strength (easier than consensus); positive values indicate relative vulnerability.*",
                self.layer3_regime_dif.to_markdown(index=False),
                "",
            ])

        md_text = "\n".join(lines)
        if path is not None:
            out_p = Path(path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(md_text, encoding="utf-8")
        return md_text

    def save(self, output_dir: str | Path, *, prefix: str = "eirt") -> Path:
        """Saves all EIRT CSVs, consensus Parquet table, and Markdown report into ``output_dir``."""
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        self.equating.scale_params.to_csv(out_dir / f"{prefix}_scale_params.csv", index=False)
        self.equating.pairwise_rho.to_csv(out_dir / f"{prefix}_pairwise_rho.csv")
        self.merged_items.to_parquet(out_dir / f"{prefix}_consensus_items.parquet", index=False)

        if not self.layer1_correlations.empty:
            self.layer1_correlations.to_csv(out_dir / f"{prefix}_layer1_spearman.csv", index=False)
            self.layer1_rho.to_csv(out_dir / f"{prefix}_layer1_rho_matrix.csv")
            self.layer1_pvals.to_csv(out_dir / f"{prefix}_layer1_pvals_matrix.csv")

        if not self.layer2_importance.empty:
            self.layer2_importance.to_csv(out_dir / f"{prefix}_layer2_importance.csv", index=False)

        if not self.layer3_regime_dif.empty:
            self.layer3_regime_dif.to_csv(out_dir / f"{prefix}_layer3_regime_dif.csv", index=False)
        if not self.layer3_regime_pvals.empty:
            self.layer3_regime_pvals.to_csv(out_dir / f"{prefix}_layer3_regime_pvals.csv", index=False)

        self.to_markdown(out_dir / f"{prefix}_report.md")
        return out_dir


class ExplanatoryIRT:
    """Domain-agnostic 3-Layer Explanatory IRT estimator driven by :class:`FeatureSchema`.

    Examples:
        >>> eirt = ExplanatoryIRT(schema=my_schema, config=EIRTConfig(n_cv_folds=5))
        >>> result = eirt.fit(cirt_result, characteristics_df)
        >>> print(f"CV R^2 = {result.cv_r2:.3f}")
        >>> result.save("OUTPUT/my_study/eirt")
    """

    def __init__(
        self,
        schema: FeatureSchema,
        config: EIRTConfig | None = None,
    ) -> None:
        self.schema = schema
        self.config = config or EIRTConfig()

    def fit(
        self,
        irt_input: CIRTResult | EquatingResult | dict[str, pd.DataFrame],
        characteristics_df: pd.DataFrame,
        *,
        eval_split: str | None = "test",
        group_order: list[str] | None = None,
        group_to_family: dict[str, str] | None = None,
        family_order: list[str] | None = None,
        use_family_dif_layer3: bool = False,
        layer2_target: str = "consensus_b_equated",
    ) -> EIRTResult:
        """Runs all three Explanatory IRT layers on the unseen evaluation items.

        Args:
            irt_input: :class:`CIRTResult`, :class:`EquatingResult`, or raw ``{group: df}`` dict.
            characteristics_df: Tabular item covariates containing ``schema.id_col`` and the
                feature columns registered in ``schema``.
            eval_split: Evaluation split value (e.g., ``'test'``) used when equating raw CIRT
                outputs; set to ``None`` if the dataset has no split column.
            group_order: Optional explicit ordering of model groups.
            group_to_family: Optional mapping ``{group_name: family_name}`` for family-level DIF.
            family_order: Optional explicit ordering of family columns.
            use_family_dif_layer3: If True and ``family_dif`` is available, run Layer 3 across
                families instead of individual models.
            layer2_target: Target consensus column for Layer 2 CV Random Forest
                (default ``'consensus_b_equated'``).
        """
        # 1. Equate item banks if not already equated
        if isinstance(irt_input, EquatingResult):
            equating = irt_input
        else:
            equating = equate_item_banks(
                irt_input,
                split_col=self.schema.split_col,
                eval_split=eval_split,
                group_order=group_order,
                group_to_family=group_to_family,
                family_order=family_order,
            )

        # 2. Align characteristics_df strictly 1-to-1 with equated evaluation item IDs
        df_chars = characteristics_df.copy()
        char_id_col = self.schema.id_col
        if char_id_col not in df_chars.columns:
            for alt in ("item_id", "id"):
                if alt in df_chars.columns:
                    char_id_col = alt
                    break
            else:
                raise KeyError(
                    f"Characteristics table missing ID column '{self.schema.id_col}'. "
                    f"Available columns: {list(df_chars.columns[:10])}"
                )

        df_chars[char_id_col] = df_chars[char_id_col].astype(str)
        df_chars = df_chars.drop_duplicates(subset=[char_id_col])

        # Filter characteristics by split if both split column and eval_split exist
        if (
            eval_split is not None
            and self.schema.split_col in df_chars.columns
            and (df_chars[self.schema.split_col].astype(str).str.lower() == eval_split.lower()).any()
        ):
            df_chars = df_chars[df_chars[self.schema.split_col].astype(str).str.lower() == eval_split.lower()]

        # Drop overlapping consensus/ID columns on right side so Pandas never renames
        # `item_id` -> `item_id_x` / `item_id_y` when merging on a different key (e.g. `id`)
        overlap_drop = [
            c for c in equating.consensus_items.columns
            if c in df_chars.columns and c != char_id_col
        ]
        if overlap_drop:
            df_chars = df_chars.drop(columns=overlap_drop)

        df_merged = pd.merge(
            equating.consensus_items,
            df_chars,
            left_on="item_id",
            right_on=char_id_col,
            how="inner",
        )
        if df_merged.empty:
            raise ValueError(
                "Zero overlapping item IDs between equated CIRT items and characteristics_df."
            )

        # 3. Layer 1 — Monotonic Spearman Correlations
        l1_table, l1_rho, l1_pvals = self._run_layer1_spearman(df_merged)

        # 4. Layer 2 — Collinearity-Pruned K-Fold CV Random Forest
        l2_imp, cv_r2, oob_r2, n_l2, feats_used, cv_strategy, pruned, rf_full = self._run_layer2_random_forest(
            df_merged, target_col=layer2_target
        )

        # 5. Layer 3 — Regime-Stratified Equated DIF
        dif_frame = (
            equating.family_dif
            if (use_family_dif_layer3 and equating.family_dif is not None)
            else equating.equated_dif
        )
        l3_dif, l3_pvals, dif_cols = self._run_layer3_regime_dif(df_merged, dif_frame)

        return EIRTResult(
            schema=self.schema,
            config=self.config,
            equating=equating,
            merged_items=df_merged,
            layer1_correlations=l1_table,
            layer1_rho=l1_rho,
            layer1_pvals=l1_pvals,
            layer2_importance=l2_imp,
            cv_r2=cv_r2,
            oob_r2=oob_r2,
            n_layer2_items=n_l2,
            layer2_features_used=feats_used,
            cv_strategy=cv_strategy,
            pruned_features=pruned,
            rf_model=rf_full,
            layer3_regime_dif=l3_dif,
            layer3_regime_pvals=l3_pvals,
            layer3_dif_columns=dif_cols,
        )

    def _run_layer1_spearman(
        self,
        df_merged: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        label_map = self.schema.label_map()
        pos_only = self.schema.positive_only_features()
        feat_list = [f for f in self.schema.layer1_features() if f in df_merged.columns]

        rows_fmt: list[dict[str, Any]] = []
        rho_dict: dict[str, list[float]] = {t: [] for t in IRT_LAYER1_TARGETS}
        pval_dict: dict[str, list[float]] = {t: [] for t in IRT_LAYER1_TARGETS}
        kept_feats: list[str] = []

        for feat in feat_list:
            s_feat = pd.to_numeric(df_merged[feat], errors="coerce")
            if feat in pos_only:
                s_feat = s_feat.where(s_feat > 0.0, np.nan)
            if s_feat.notna().sum() < 15 or float(s_feat.std()) <= 1e-12:
                continue

            kept_feats.append(feat)
            rec: dict[str, Any] = {
                "feature": feat,
                "label": label_map.get(feat, feat),
                "n_valid": int(s_feat.notna().sum()),
            }

            for tgt in IRT_LAYER1_TARGETS:
                if tgt not in df_merged.columns:
                    rec[tgt] = "N/A"
                    rho_dict[tgt].append(np.nan)
                    pval_dict[tgt].append(np.nan)
                    continue

                s_tgt = pd.to_numeric(df_merged[tgt], errors="coerce")
                valid = s_feat.notna() & s_tgt.notna()
                if int(valid.sum()) >= 15 and float(s_feat[valid].std()) > 1e-12 and float(s_tgt[valid].std()) > 1e-12:
                    res = spearmanr(s_feat[valid], s_tgt[valid])
                    rho_v = float(res.statistic)
                    p_v = float(res.pvalue)
                    rec[tgt] = f"{rho_v:+.3f}{_format_stars(p_v)}"
                    rho_dict[tgt].append(rho_v)
                    pval_dict[tgt].append(p_v)
                else:
                    rec[tgt] = "N/A"
                    rho_dict[tgt].append(np.nan)
                    pval_dict[tgt].append(np.nan)

            rows_fmt.append(rec)

        df_fmt = pd.DataFrame(rows_fmt)
        df_rho = pd.DataFrame(rho_dict, index=kept_feats)
        df_pvals = pd.DataFrame(pval_dict, index=kept_feats)
        df_rho.index.name = "feature"
        df_pvals.index.name = "feature"
        return df_fmt, df_rho, df_pvals

    def _run_layer2_random_forest(
        self,
        df_merged: pd.DataFrame,
        *,
        target_col: str = "consensus_b_equated",
    ) -> tuple[pd.DataFrame, float, float, int, list[str], str, list[tuple[str, str, float]], RandomForestRegressor | None]:
        cfg = self.config
        label_map = self.schema.label_map()
        candidates = [f for f in self.schema.layer2_features() if f in df_merged.columns]

        # Greedy collinearity pruning (preserves schema ordering priority)
        kept: list[str] = []
        pruned: list[tuple[str, str, float]] = []
        for feat in candidates:
            s_f = pd.to_numeric(df_merged[feat], errors="coerce")
            if s_f.notna().sum() < 20 or float(s_f.std()) <= 1e-12:
                continue
            is_dup = False
            for k in kept:
                pair = pd.DataFrame({"a": s_f, "b": pd.to_numeric(df_merged[k], errors="coerce")}).dropna()
                if len(pair) >= 20:
                    r_val = float(spearmanr(pair["a"], pair["b"]).statistic)
                    if np.isfinite(r_val) and abs(r_val) >= cfg.collinearity_rho_max:
                        pruned.append((feat, k, r_val))
                        is_dup = True
                        break
            if not is_dup:
                kept.append(feat)

        if not kept or target_col not in df_merged.columns:
            return pd.DataFrame(), np.nan, np.nan, 0, [], f"{cfg.n_cv_folds}-Fold", pruned, None

        num_df = df_merged[kept + [target_col]].apply(pd.to_numeric, errors="coerce")
        valid_mask = num_df.notna().all(axis=1)

        # Optional spatial / scene-disjoint grouping via GroupKFold
        group_col = cfg.cv_group_col
        use_group_cv = False
        groups_arr: np.ndarray | None = None
        n_unique_groups = 0

        if group_col is not None and group_col in df_merged.columns:
            g_series = df_merged[group_col]
            valid_mask &= g_series.notna()
            groups_cand = g_series.loc[valid_mask].astype(str).to_numpy()
            n_unique_groups = int(len(np.unique(groups_cand)))
            if n_unique_groups >= cfg.n_cv_folds:
                use_group_cv = True
                groups_arr = groups_cand

        work = num_df.loc[valid_mask].reset_index(drop=True)
        n_items = len(work)
        if n_items < max(25, cfg.n_cv_folds * 5):
            return pd.DataFrame(), np.nan, np.nan, n_items, kept, f"{cfg.n_cv_folds}-Fold", pruned, None

        X = work[kept].astype(np.float64)
        y = work[target_col].to_numpy(dtype=np.float64)

        if use_group_cv and groups_arr is not None:
            splitter = GroupKFold(n_splits=cfg.n_cv_folds)
            split_iter = list(splitter.split(X, y, groups=groups_arr))
            cv_strategy = f"{cfg.n_cv_folds}-Fold GroupKFold (`{group_col}`, {n_unique_groups:,} groups)"
        else:
            splitter = KFold(n_splits=cfg.n_cv_folds, shuffle=True, random_state=cfg.random_state)
            split_iter = list(splitter.split(X))
            cv_strategy = f"{cfg.n_cv_folds}-Fold KFold"
        oof_preds = np.zeros_like(y)
        fold_perms: list[np.ndarray] = []

        for fold_idx, (tr_idx, va_idx) in enumerate(split_iter):
            rf_k = RandomForestRegressor(
                n_estimators=cfg.rf_n_estimators,
                min_samples_leaf=cfg.rf_min_samples_leaf,
                max_features="sqrt",
                random_state=cfg.random_state + fold_idx,
                n_jobs=cfg.n_jobs,
            )
            rf_k.fit(X.iloc[tr_idx], y[tr_idx])
            oof_preds[va_idx] = rf_k.predict(X.iloc[va_idx])
            perm = permutation_importance(
                rf_k,
                X.iloc[va_idx],
                y[va_idx],
                n_repeats=cfg.perm_n_repeats,
                random_state=cfg.random_state + fold_idx,
                n_jobs=cfg.n_jobs,
            )
            fold_perms.append(perm.importances_mean)

        cv_r2 = float(r2_score(y, oof_preds))

        rf_full = RandomForestRegressor(
            n_estimators=max(cfg.rf_n_estimators, 400),
            min_samples_leaf=cfg.rf_min_samples_leaf,
            max_features="sqrt",
            oob_score=True,
            random_state=cfg.random_state,
            n_jobs=cfg.n_jobs,
        )
        rf_full.fit(X, y)
        oob_r2 = float(rf_full.oob_score_)

        perm_mat = np.vstack(fold_perms)
        df_imp = pd.DataFrame({
            "feature": kept,
            "label": [label_map.get(f, f) for f in kept],
            "cv_perm_importance_mean": np.round(np.mean(perm_mat, axis=0), 4),
            "cv_perm_importance_sd": np.round(np.std(perm_mat, axis=0), 4),
            "rf_impurity_importance": np.round(rf_full.feature_importances_, 4),
        }).sort_values("cv_perm_importance_mean", ascending=False).reset_index(drop=True)

        return df_imp, cv_r2, oob_r2, n_items, kept, cv_strategy, pruned, rf_full

    def _run_layer3_regime_dif(
        self,
        df_merged: pd.DataFrame,
        dif_frame: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
        if not self.schema.regimes:
            return pd.DataFrame(), pd.DataFrame(), []

        dif_cols = list(dif_frame.columns)
        has_multi_group = len(dif_cols) >= 2

        df_reg = df_merged.copy()
        if has_multi_group:
            # Avoid column-name collisions if a group name matches a characteristic column
            dif_aligned = dif_frame.reindex(df_reg["item_id"].astype(str))
            for col in dif_cols:
                df_reg[f"__dif__{col}"] = dif_aligned[col].to_numpy(dtype=np.float64)

        n_total = len(df_reg)
        val_rows: list[dict[str, Any]] = []
        pval_rows: list[dict[str, Any]] = []

        for dim_spec in self.schema.regimes:
            for bin_spec in dim_spec.bins:
                mask = bin_spec.evaluate(df_reg)
                n_bin = int(np.sum(mask))
                if n_bin < dim_spec.min_bin_count:
                    continue

                sub = df_reg.loc[mask]
                v_rec: dict[str, Any] = {
                    "dimension": dim_spec.name,
                    "regime_bin": bin_spec.label,
                    "n": n_bin,
                    "pct": round(100.0 * n_bin / max(n_total, 1), 1),
                    "consensus_b": round(float(sub["consensus_b_equated"].mean()), 3),
                    "consensus_d": round(float(sub["consensus_d"].mean()), 3),
                }

                if has_multi_group:
                    v_rec["dif_std"] = round(float(sub["dif_b_std"].mean()), 3)
                    means: dict[str, float] = {}
                    arrays_for_omni: list[np.ndarray] = []

                    p_rec: dict[str, Any] = {
                        "dimension": dim_spec.name,
                        "regime_bin": bin_spec.label,
                        "n": n_bin,
                    }

                    for col in dif_cols:
                        arr = sub[f"__dif__{col}"].to_numpy(dtype=np.float64)
                        arr_valid = arr[np.isfinite(arr)]
                        m_val = float(np.mean(arr_valid)) if len(arr_valid) > 0 else np.nan
                        means[col] = m_val
                        v_rec[col] = round(m_val, 3) if np.isfinite(m_val) else np.nan
                        p_rec[col] = _safe_wilcoxon_vs_zero(arr_valid)
                        arrays_for_omni.append(arr)

                    # Omnibus cross-group test: Friedman for >= 3 groups; paired Wilcoxon for 2 groups
                    omni_p = np.nan
                    try:
                        finite_rows = np.all(np.column_stack([np.isfinite(a) for a in arrays_for_omni]), axis=1)
                        if int(np.sum(finite_rows)) >= 5:
                            clean_arrays = [a[finite_rows] for a in arrays_for_omni]
                            if len(clean_arrays) >= 3:
                                _, omni_p = friedmanchisquare(*clean_arrays)
                            elif len(clean_arrays) == 2:
                                diff_2 = clean_arrays[0] - clean_arrays[1]
                                omni_p = _safe_wilcoxon_vs_zero(diff_2)
                    except Exception:
                        omni_p = np.nan

                    p_str = (
                        "<0.001**"
                        if (np.isfinite(omni_p) and omni_p < 0.001)
                        else (f"{omni_p:.3f}*" if (np.isfinite(omni_p) and omni_p < 0.05) else (f"{omni_p:.3f}" if np.isfinite(omni_p) else "N/A"))
                    )
                    valid_means = {k: v for k, v in means.items() if np.isfinite(v)}
                    v_rec["best_group"] = min(valid_means, key=valid_means.get) if valid_means else "N/A"  # type: ignore[arg-type]
                    v_rec["worst_group"] = max(valid_means, key=valid_means.get) if valid_means else "N/A"  # type: ignore[arg-type]
                    v_rec["omnibus_p"] = p_str
                    p_rec["omnibus_p"] = float(omni_p) if np.isfinite(omni_p) else np.nan
                    pval_rows.append(p_rec)

                val_rows.append(v_rec)

        return pd.DataFrame(val_rows), pd.DataFrame(pval_rows), (dif_cols if has_multi_group else [])
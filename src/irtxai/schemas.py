"""Declarative Pydantic v2 configuration and domain-schema models for ``irtxai``.

Replaces global ``.env`` / ``globals.py`` state with explicit, validated, YAML-serializable
schemas so the exact same statistical core (``discount``, ``cirt``, ``eirt``, ``viz``)
runs unchanged across SAR ship detection, optical MS COCO detection, multispectral
HLS Burn Scars segmentation, and arbitrary external user benchmarks.

Compatible with Python >= 3.10 and Pydantic >= 2.5.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

_ENV_VAR_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?))?\}")


def expand_env_vars(value: Any) -> Any:
    """Recursively expands ``${VAR}`` or ``${VAR:-default}`` inside loaded YAML dicts."""
    if isinstance(value, str):
        def _replace(match: re.Match[str]) -> str:
            var_name = match.group(1)
            default_val = match.group(2)
            env_val = os.environ.get(var_name)
            if env_val is not None:
                return env_val
            if default_val is not None:
                return default_val
            return match.group(0)

        return _ENV_VAR_PATTERN.sub(_replace, value)
    if isinstance(value, dict):
        return {k: expand_env_vars(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expand_env_vars(v) for v in value]
    return value


class _YAMLBaseModel(BaseModel):
    """Base Pydantic v2 model with strict typo rejection and YAML load/save helpers."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    @classmethod
    def from_yaml(cls, path: str | Path, *, expand_env: bool = True) -> Any:
        """Loads and validates a model instance from a YAML file."""
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if expand_env:
            raw = expand_env_vars(raw)
        return cls.model_validate(raw)

    def to_yaml(self, path: str | Path) -> Path:
        """Serializes this validated model cleanly to a YAML file."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.model_dump(mode="json", exclude_none=True)
        out_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
        return out_path


# =============================================================================
# DECLARATIVE FEATURE & PHYSICAL REGIME SCHEMAS (DOMAIN-AGNOSTIC EIRT CONTRACT)
# =============================================================================
class FeatureSpec(_YAMLBaseModel):
    """Metadata describing one measurable covariate column in a CharacteristicsTable."""

    name: str = Field(..., min_length=1, description="Exact column name in the characteristics table.")
    label: str = Field(..., min_length=1, description="Human-readable display label (supports LaTeX math).")
    group: str = Field(default="general", description="Logical pillar/group (e.g., geometry, radiometrics, pose).")
    units: str | None = Field(default=None, description="Optional physical units (e.g., 'px^2', 'dB', 'deg').")
    include_layer1: bool = Field(default=True, description="Include in Layer 1 Spearman correlation matrix.")
    include_layer2: bool = Field(
        default=True,
        description="Include in Layer 2 orthogonal Random Forest feature set.",
    )
    is_binary: bool = Field(default=False, description="Skip continuous PDP/ICE plotting if True.")
    positive_only: bool = Field(
        default=False,
        description="If True, filter out <= 0 sentinel values (e.g., nearest_neighbor_px = -1 when isolated).",
    )


class RegimeCondition(_YAMLBaseModel):
    """One atomic boolean predicate evaluated on a DataFrame column."""

    column: str = Field(..., min_length=1, description="Column name in the characteristics DataFrame.")
    op: Literal[
        "lt",
        "le",
        "gt",
        "ge",
        "eq",
        "ne",
        "between",
        "in",
        "quantile_le",
        "quantile_ge",
        "quantile_between",
        "notna",
    ] = Field(..., description="Comparison operator.")
    value: float | int | str | bool | list[Any] | None = Field(
        default=None,
        description="Threshold, lower bound, target value, or list of allowed values.",
    )
    value_hi: float | None = Field(
        default=None,
        description="Upper bound for 'between' or 'quantile_between' operators.",
    )
    inclusive_lo: bool = Field(default=True, description="Include lower bound in 'between' operators.")
    inclusive_hi: bool = Field(default=False, description="Include upper bound in 'between' operators.")
    case_insensitive: bool = Field(
        default=True,
        description="Normalize string comparisons to lowercase for 'eq', 'ne', and 'in'.",
    )

    @model_validator(mode="after")
    def _validate_bounds(self) -> RegimeCondition:
        if self.op in {"between", "quantile_between"}:
            if self.value is None or self.value_hi is None:
                raise ValueError(f"Operator '{self.op}' requires both 'value' and 'value_hi'.")
        elif self.op != "notna" and self.value is None:
            raise ValueError(f"Operator '{self.op}' requires 'value' to be set.")
        return self

    def evaluate(self, df: pd.DataFrame) -> np.ndarray:
        """Evaluates this predicate on ``df``, returning a boolean NumPy mask of length ``len(df)``."""
        if self.column not in df.columns:
            return np.zeros(len(df), dtype=bool)

        series = df[self.column]

        if self.op == "notna":
            return series.notna().to_numpy(dtype=bool)

        # String / categorical matching
        if isinstance(self.value, str) or (
            isinstance(self.value, list) and any(isinstance(v, str) for v in self.value)
        ):
            s_str = series.astype(str)
            if self.case_insensitive:
                s_str = s_str.str.strip().str.lower()
                if self.op == "eq":
                    return (s_str == str(self.value).strip().lower()).to_numpy(dtype=bool)
                if self.op == "ne":
                    return (s_str != str(self.value).strip().lower()).to_numpy(dtype=bool)
                if self.op == "in":
                    allowed = {str(v).strip().lower() for v in self.value}  # type: ignore[union-attr]
                    return s_str.isin(allowed).to_numpy(dtype=bool)
            else:
                if self.op == "eq":
                    return (s_str == str(self.value)).to_numpy(dtype=bool)
                if self.op == "ne":
                    return (s_str != str(self.value)).to_numpy(dtype=bool)
                if self.op == "in":
                    return s_str.isin(self.value).to_numpy(dtype=bool)  # type: ignore[arg-type]
            raise ValueError(f"Operator '{self.op}' is not supported for string values on '{self.column}'.")

        # Numeric comparisons (NaN rows safely evaluate to False)
        vals = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
        valid = np.isfinite(vals)
        if not np.any(valid):
            return np.zeros(len(df), dtype=bool)

        if self.op == "lt":
            return valid & (vals < float(self.value))  # type: ignore[arg-type]
        if self.op == "le":
            return valid & (vals <= float(self.value))  # type: ignore[arg-type]
        if self.op == "gt":
            return valid & (vals > float(self.value))  # type: ignore[arg-type]
        if self.op == "ge":
            return valid & (vals >= float(self.value))  # type: ignore[arg-type]
        if self.op == "eq":
            return valid & (vals == float(self.value))  # type: ignore[arg-type]
        if self.op == "ne":
            return valid & (vals != float(self.value))  # type: ignore[arg-type]
        if self.op == "in":
            allowed_num = [float(v) for v in self.value]  # type: ignore[union-attr]
            return valid & np.isin(vals, allowed_num)
        if self.op == "between":
            lo = float(self.value)  # type: ignore[arg-type]
            hi = float(self.value_hi)  # type: ignore[arg-type]
            m_lo = (vals >= lo) if self.inclusive_lo else (vals > lo)
            m_hi = (vals <= hi) if self.inclusive_hi else (vals < hi)
            return valid & m_lo & m_hi
        if self.op == "quantile_le":
            q_val = float(np.nanquantile(vals[valid], float(self.value)))  # type: ignore[arg-type]
            return valid & (vals <= q_val)
        if self.op == "quantile_ge":
            q_val = float(np.nanquantile(vals[valid], float(self.value)))  # type: ignore[arg-type]
            return valid & (vals >= q_val)
        if self.op == "quantile_between":
            q_lo = float(np.nanquantile(vals[valid], float(self.value)))  # type: ignore[arg-type]
            q_hi = float(np.nanquantile(vals[valid], float(self.value_hi)))  # type: ignore[arg-type]
            m_lo = (vals >= q_lo) if self.inclusive_lo else (vals > q_lo)
            m_hi = (vals <= q_hi) if self.inclusive_hi else (vals < q_hi)
            return valid & m_lo & m_hi

        raise ValueError(f"Unsupported operator: {self.op}")


class RegimeBinSpec(_YAMLBaseModel):
    """One discrete physical/architectural bin defined as AND/OR of atomic conditions."""

    label: str = Field(..., min_length=1, description="Display label for this regime bin.")
    all_of: list[RegimeCondition] = Field(
        default_factory=list,
        description="All conditions in this list must hold (logical AND).",
    )
    any_of: list[RegimeCondition] = Field(
        default_factory=list,
        description="At least one condition in this list must hold (logical OR).",
    )

    @model_validator(mode="after")
    def _require_non_empty(self) -> RegimeBinSpec:
        if not self.all_of and not self.any_of:
            raise ValueError(f"RegimeBinSpec '{self.label}' must define at least one condition in 'all_of' or 'any_of'.")
        return self

    def evaluate(self, df: pd.DataFrame) -> np.ndarray:
        """Evaluates this bin's compound predicate on ``df``."""
        mask = np.ones(len(df), dtype=bool)
        for cond in self.all_of:
            mask &= cond.evaluate(df)
        if self.any_of:
            or_mask = np.zeros(len(df), dtype=bool)
            for cond in self.any_of:
                or_mask |= cond.evaluate(df)
            mask &= or_mask
        return mask


class RegimeDimensionSpec(_YAMLBaseModel):
    """A physical or architectural stratification dimension containing ordered bins."""

    name: str = Field(..., min_length=1, description="Dimension header (e.g., 'Target Scale (FPN Strides)').")
    bins: list[RegimeBinSpec] = Field(..., min_length=2, description="Ordered discrete regime bins.")
    min_bin_count: int = Field(default=10, ge=1, description="Minimum valid items required to evaluate a bin.")


class FeatureSchema(_YAMLBaseModel):
    """Complete declarative domain schema consumed by ``ExplanatoryIRT`` and ``viz``."""

    name: str = Field(..., min_length=1, description="Schema identifier (e.g., 'ossdd_dual_pol_sar', 'coco_person').")
    domain: str = Field(default="generic", description="Modality label (e.g., 'sar', 'optical', 'multispectral').")
    id_col: str = Field(default="id", description="Primary item identifier column.")
    split_col: str = Field(default="split", description="Optional split column (train/val/test).")
    features: list[FeatureSpec] = Field(default_factory=list, description="Registered physical/domain covariates.")
    regimes: list[RegimeDimensionSpec] = Field(
        default_factory=list,
        description="Layer 3 discrete regime stratification dimensions.",
    )
    dif_pdp_features: list[str] = Field(
        default_factory=list,
        description="Optional ordered subset of continuous features for multi-model DIF PDP grids.",
    )

    @model_validator(mode="after")
    def _check_unique_features(self) -> FeatureSchema:
        seen: set[str] = set()
        for feat in self.features:
            if feat.name in seen:
                raise ValueError(f"Duplicate feature name '{feat.name}' in FeatureSchema '{self.name}'.")
            seen.add(feat.name)
        return self

    def label_map(self) -> dict[str, str]:
        """Returns ``{column_name: display_label}`` for plotting and tables."""
        return {f.name: f.label for f in self.features}

    def layer1_features(self) -> list[str]:
        """Returns ordered feature column names enabled for Layer 1 Spearman analysis."""
        return [f.name for f in self.features if f.include_layer1]

    def layer2_features(self) -> list[str]:
        """Returns ordered orthogonal feature column names enabled for Layer 2 CV Random Forest."""
        return [f.name for f in self.features if f.include_layer2]

    def binary_features(self) -> set[str]:
        """Returns the set of binary/indicator feature names skipped in continuous PDP plots."""
        return {f.name for f in self.features if f.is_binary}

    def positive_only_features(self) -> set[str]:
        """Returns feature names where ``<= 0`` values represent missing/isolated sentinels."""
        return {f.name for f in self.features if f.positive_only}


# =============================================================================
# PIPELINE MODULE CONFIGS (DISCOUNT, CIRT, EIRT, STUDY)
# =============================================================================
class DiscountConfig(_YAMLBaseModel):
    """Configuration for the Logit-SDT Epistemic Discount."""

    method: Literal["logit_sdt", "none"] = Field(
        default="logit_sdt",
        description="'logit_sdt' applies open-set FP clutter discounting; 'none' passes raw responses through.",
    )
    baseline: Literal["min-active", "terminal", "causal"] = Field(
        default="min-active",
        description=(
            "'min-active' anchors CSR to the lowest rolling-median active epoch (robust to late overfitting); "
            "'terminal' anchors to the final window (Paper 1 exact); "
            "'causal' uses a fixed zero-lookahead floor `causal_csr0` (for online training / model zoos)."
        ),
    )
    gamma: float = Field(default=1.0, ge=0.0, description="Logit-space scaling factor gamma.")
    epsilon: float = Field(default=1.0, gt=0.0, description="Stabilization constant in CSR = E_FP / (E_TP + eps).")
    prob_clip_eps: float = Field(default=1e-5, gt=0.0, lt=0.1, description="Probability clipping epsilon before logit.")
    terminal_fraction: float = Field(
        default=0.10,
        gt=0.0,
        le=0.5,
        description="Fraction of trailing checkpoints used when baseline='terminal'.",
    )
    active_tp_fraction: float = Field(
        default=0.50,
        gt=0.0,
        le=1.0,
        description="Minimum fraction of peak E_TP defining the active window for baseline='min-active'.",
    )
    rolling_window: int = Field(default=5, ge=1, description="Centered rolling median window for CSR smoothing.")
    causal_csr0: float = Field(
        default=0.05,
        gt=0.0,
        description="Reference clean clutter-to-signal floor CSR_0 used when baseline='causal'.",
    )
    preserve_exact_zeros: bool = Field(
        default=True,
        description="Keep exact zero misses (raw <= prob_clip_eps) pinned to 0.0 after logit shift.",
    )


class CIRTConfig(_YAMLBaseModel):
    """Configuration for Continuous Item Response Theory (longitudinal or cross-sectional)."""

    pool_mode: Literal["longitudinal", "cross-sectional"] = Field(
        default="longitudinal",
        description=(
            "'longitudinal' fits one linked ability trajectory per model across epochs; "
            "'cross-sectional' fits a single pooled latent scale across a zoo of distinct models."
        ),
    )
    model_type: Literal["4pl", "3pl-upper"] = Field(
        default="4pl",
        description=(
            "'4pl' fits (a, b, c, d) — recommended for pretrained runs or cross-sectional model zoos; "
            "'3pl-upper' fixes c_i = 0 — recommended for from-scratch trajectories with Epoch-0 left-censoring."
        ),
    )
    theta_eps: float = Field(default=0.01, gt=0.0, lt=0.2, description="Clipping floor for initial logit ability.")
    warmup_winsor_quantile: float = Field(
        default=0.08,
        ge=0.0,
        lt=0.4,
        description="Bottom quantile winsorized in longitudinal mode so Epoch-0 collapses do not stretch the scale.",
    )
    outer_saturation_z: float = Field(
        default=2.8,
        gt=1.0,
        description="Soft tanh saturation knee on standardized initial ability z-scores.",
    )
    n_em_rounds: int = Field(
        default=1,
        ge=1,
        le=5,
        description="Number of ICC -> Gauss-Newton theta refinement rounds before final item-parameter pass.",
    )
    gn_iters: int = Field(default=5, ge=1, le=20, description="Gauss-Newton iterations per theta refinement step.")
    gn_damping: float | None = Field(
        default=None,
        gt=0.0,
        description="Optional fixed MAP Gauss-Newton damping (None = automatic N-scaled damping).",
    )
    workers: int = Field(default=8, ge=1, description="CPU worker processes for parallel ICC fitting.")
    chunk_size: int = Field(default=512, ge=32, description="Items per multiprocessing chunk.")
    fit_all_splits: bool = Field(
        default=True,
        description="If True, fit final item parameters for train/val items too on the test-calibrated theta scale.",
    )


class EIRTConfig(_YAMLBaseModel):
    """Configuration for the domain-agnostic 3-Layer Explanatory IRT engine."""

    n_cv_folds: int = Field(default=5, ge=2, le=20, description="Cross-validation folds for Layer 2 Random Forest.")
    cv_group_col: str | None = Field(default = None, description = (
            "Optional grouping column in characteristics_df (e.g., 'tile_stem', 'mgrs_tile', 'image_fname') "
            "to enforce spatially or scene-disjoint GroupKFold cross-validation in Layer 2."
            ),
    )
    rf_n_estimators: int = Field(default=400, ge=50, description="Trees per fold in Layer 2 Random Forest.")
    rf_min_samples_leaf: int = Field(default=5, ge=1, description="Minimum samples per leaf in Layer 2 RF.")
    perm_n_repeats: int = Field(default=10, ge=2, description="Permutation importance repeats per CV fold.")
    collinearity_rho_max: float = Field(
        default=0.98,
        gt=0.5,
        le=1.0,
        description="Automatic duplicate-feature pruning threshold (|Spearman rho| >= threshold).",
    )
    random_state: int = Field(default=42, description="Deterministic RNG seed.")
    n_jobs: int = Field(default=-1, description="Parallel jobs for scikit-learn (-1 = all cores).")


class StudyConfig(_YAMLBaseModel):
    """Top-level declarative experiment configuration for the optional ``IRTStudy`` facade."""

    study_name: str = Field(..., min_length=1, description="Human-readable study identifier.")
    responses_path: Path = Field(..., description="Path to wide responses Feather/Parquet or tidy CSV.")
    characteristics_path: Path | None = Field(default=None, description="Optional path to item characteristics table.")
    subjects_meta_path: Path | None = Field(default=None, description="Optional path to subjects metadata / FP energies.")
    output_dir: Path = Field(..., description="Output directory for derived tables, reports, and figures.")
    eval_split: str | None = Field(
        default="test",
        description="Split value used to calibrate theta & EIRT (set to None if dataset has no split column).",
    )
    schema_name: str | None = Field(
        default=None,
        description="Built-in domain schema registry key (e.g., 'ossdd_sar', 'coco_person', 'hls_burn_scars').",
    )
    schema_yaml: Path | None = Field(
        default=None,
        description="Optional custom FeatureSchema YAML file (overrides schema_name if provided).",
    )
    discount: DiscountConfig = Field(default_factory=DiscountConfig)
    cirt: CIRTConfig = Field(default_factory=CIRTConfig)
    eirt: EIRTConfig = Field(default_factory=EIRTConfig)
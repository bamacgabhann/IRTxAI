"""IRTxAI: Explainable AI via Epistemic-Discounted Continuous Item Response Theory.

Uses PEP 562 lazy attribute loading so ``import irtxai`` stays instant, side-effect free,
and compatible with ``python -m irtxai.<module>`` without RuntimeWarnings.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

__version__ = "0.2.0"

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # Configs & declarative domain schemas
    "CIRTConfig": ("irtxai.schemas", "CIRTConfig"),
    "DiscountConfig": ("irtxai.schemas", "DiscountConfig"),
    "EIRTConfig": ("irtxai.schemas", "EIRTConfig"),
    "FeatureSchema": ("irtxai.schemas", "FeatureSchema"),
    "FeatureSpec": ("irtxai.schemas", "FeatureSpec"),
    "RegimeBinSpec": ("irtxai.schemas", "RegimeBinSpec"),
    "RegimeCondition": ("irtxai.schemas", "RegimeCondition"),
    "RegimeDimensionSpec": ("irtxai.schemas", "RegimeDimensionSpec"),
    "StudyConfig": ("irtxai.schemas", "StudyConfig"),
    # Layer 1: Stateless math engines
    "DiscountResult": ("irtxai.core.discount", "DiscountResult"),
    "apply_epistemic_discount": ("irtxai.core.discount", "apply_epistemic_discount"),
    "apply_logit_shift": ("irtxai.core.discount", "apply_logit_shift"),
    "compute_csr_and_delta": ("irtxai.core.discount", "compute_csr_and_delta"),
    "CIRTResult": ("irtxai.core.cirt", "CIRTResult"),
    "ContinuousIRT": ("irtxai.core.cirt", "ContinuousIRT"),
    "GlobalScaleAnchor": ("irtxai.core.cirt", "GlobalScaleAnchor"),
    "compute_fisher_item_information": ("irtxai.core.cirt", "compute_fisher_item_information"),
    "compute_outfit_mse": ("irtxai.core.cirt", "compute_outfit_mse"),
    "compute_peak_fisher_information": ("irtxai.core.cirt", "compute_peak_fisher_information"),
    "continuous_logistic_4pl": ("irtxai.core.cirt", "continuous_logistic_4pl"),
    "fit_single_item_icc": ("irtxai.core.cirt", "fit_single_item_icc"),
    "update_theta_gauss_newton": ("irtxai.core.cirt", "update_theta_gauss_newton"),
    "CalibrationConfig": ("irtxai.core.calibration", "CalibrationConfig"),
    "CalibrationResult": ("irtxai.core.calibration", "CalibrationResult"),
    "assign_deterministic_image_folds": ("irtxai.core.calibration", "assign_deterministic_image_folds"),
    "calibrate_empirical_precision": ("irtxai.core.calibration", "calibrate_empirical_precision"),
    "load_fp_histograms_npz": ("irtxai.core.calibration", "load_fp_histograms_npz"),
    "plot_calibration_curves": ("irtxai.core.calibration", "plot_calibration_curves"),
    "save_fp_histograms_npz": ("irtxai.core.calibration", "save_fp_histograms_npz"),
    "EquatingResult": ("irtxai.core.equating", "EquatingResult"),
    "equate_item_banks": ("irtxai.core.equating", "equate_item_banks"),
    "DimensionalityAuditResult": ("irtxai.core.diagnostics", "DimensionalityAuditResult"),
    "audit_dif_dimensionality": ("irtxai.core.diagnostics", "audit_dif_dimensionality"),
    "audit_residual_dimensionality": ("irtxai.core.diagnostics", "audit_residual_dimensionality"),
    "plot_dimensionality_audit": ("irtxai.core.diagnostics", "plot_dimensionality_audit"),
    "MIRTConfig": ("irtxai.core.mirt", "MIRTConfig"),
    "MIRTResult": ("irtxai.core.mirt", "MIRTResult"),
    "MultidimensionalIRT": ("irtxai.core.mirt", "MultidimensionalIRT"),
    "plot_mirt_capability_map": ("irtxai.core.mirt", "plot_mirt_capability_map"),
    "plot_bifactor_ecv_and_profiles": ("irtxai.core.mirt", "plot_bifactor_ecv_and_profiles"),
    # Layer 2: Domain-agnostic Explanatory IRT
    "EIRTResult": ("irtxai.eirt.engine", "EIRTResult"),
    "ExplanatoryIRT": ("irtxai.eirt.engine", "ExplanatoryIRT"),
    # Layer 3: Optional Study orchestrator & schema registry
    "IRTStudy": ("irtxai.study", "IRTStudy"),
    "get_schema": ("irtxai.study", "get_schema"),
    "list_schemas": ("irtxai.study", "list_schemas"),
    "register_schema": ("irtxai.study", "register_schema"),
}

__all__ = ["__version__", *_LAZY_EXPORTS.keys()]


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        mod_name, attr_name = _LAZY_EXPORTS[name]
        module = import_module(mod_name)
        return getattr(module, attr_name)
    raise AttributeError(f"module 'irtxai' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)
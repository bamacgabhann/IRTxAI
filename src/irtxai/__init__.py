"""IRTxAI: Explainable AI via Epistemic-Discounted 4PL Item Response Theory."""

from importlib import import_module
from typing import Any

__version__ = "0.1.0"

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "apply_epistemic_discount": ("irtxai.epistemic_discount", "apply_epistemic_discount"),
    "calculate_epistemic_discount_vector": ("irtxai.epistemic_discount", "calculate_epistemic_discount_vector"),
    "continuous_logistic_4pl": ("irtxai.continuous_irt", "continuous_logistic_4pl"),
    "fit_single_item_icc": ("irtxai.continuous_irt", "fit_single_item_icc"),
    "update_theta_gauss_newton": ("irtxai.continuous_irt", "update_theta_gauss_newton"),
    "analyze_cirt_outputs": ("irtxai.explanatory_irt", "analyze_cirt_outputs"),
    "compare_standard_vs_irt_weighted": (
        "irtxai.compare_irt_training_experiment",
        "compare_standard_vs_irt_weighted",
    ),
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
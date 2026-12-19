"""Publication visualization helpers for ``irtxai``.

Uses PEP 562 lazy attribute loading so ``python -m irtxai.viz.spatial_maps`` runs
cleanly without triggering ``runpy`` eager-import warnings.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "COLORBLIND_PALETTE": ("irtxai.viz.style", "COLORBLIND_PALETTE"),
    "PUBLICATION_RC": ("irtxai.viz.style", "PUBLICATION_RC"),
    "get_group_colors": ("irtxai.viz.style", "get_group_colors"),
    "save_figure": ("irtxai.viz.style", "save_figure"),
    "use_publication_style": ("irtxai.viz.style", "use_publication_style"),
    "plot_learning_dynamics": ("irtxai.viz.plots", "plot_learning_dynamics"),
    "plot_wright_map_and_information": ("irtxai.viz.plots", "plot_wright_map_and_information"),
    "plot_eirt_layer1_heatmap": ("irtxai.viz.plots", "plot_eirt_layer1_heatmap"),
    "plot_eirt_layer2_importance": ("irtxai.viz.plots", "plot_eirt_layer2_importance"),
    "plot_eirt_pdp_ice": ("irtxai.viz.plots", "plot_eirt_pdp_ice"),
    "plot_eirt_layer3_dif_heatmap": ("irtxai.viz.plots", "plot_eirt_layer3_dif_heatmap"),
    "build_tile_4pl_rasters": ("irtxai.viz.spatial_maps", "build_tile_4pl_rasters"),
    "export_spatial_4pl_geotiff": ("irtxai.viz.spatial_maps", "export_spatial_4pl_geotiff"),
    "plot_spatial_4pl_tile_showcase": ("irtxai.viz.spatial_maps", "plot_spatial_4pl_tile_showcase"),
    "select_showcase_tiles": ("irtxai.viz.spatial_maps", "select_showcase_tiles"),
}

__all__ = list(_LAZY_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        mod_name, attr_name = _LAZY_EXPORTS[name]
        return getattr(import_module(mod_name), attr_name)
    raise AttributeError(f"module 'irtxai.viz' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)
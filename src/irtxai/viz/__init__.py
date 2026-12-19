"""Publication visualization helpers for ``irtxai``."""

from __future__ import annotations

from irtxai.viz.plots import (
    plot_eirt_layer1_heatmap,
    plot_eirt_layer2_importance,
    plot_eirt_layer3_dif_heatmap,
    plot_eirt_pdp_ice,
    plot_learning_dynamics,
    plot_wright_map_and_information,
)
from irtxai.viz.style import (
    COLORBLIND_PALETTE,
    PUBLICATION_RC,
    get_group_colors,
    save_figure,
    use_publication_style,
)

__all__ = [
    "COLORBLIND_PALETTE",
    "PUBLICATION_RC",
    "get_group_colors",
    "save_figure",
    "use_publication_style",
    "plot_learning_dynamics",
    "plot_wright_map_and_information",
    "plot_eirt_layer1_heatmap",
    "plot_eirt_layer2_importance",
    "plot_eirt_pdp_ice",
    "plot_eirt_layer3_dif_heatmap",
]
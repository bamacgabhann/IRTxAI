"""Built-in SAR ship detection ``FeatureSchema`` presets for ``irtxai``.

Provides validated, YAML-serializable schemas for:
  - ``SAR_SINGLE_POL_SCHEMA``: Paper 1 single-polarization polygon benchmarks
    (SSDD & HRSID, 800x800 FPN strides).
  - ``OSSDD_DUAL_POL_SCHEMA``: Dual-polarization Sentinel-1 HBB + bright-core
    benchmarks (OSSDD, 512x512 FPN strides + VV/VH channel contrast).

Pure Pydantic v2 definitions — zero OpenCV/GDAL runtime dependency.
Compatible with Python >= 3.10.
"""

from __future__ import annotations

from irtxai.schemas import (
    FeatureSchema,
    FeatureSpec,
    RegimeBinSpec,
    RegimeCondition,
    RegimeDimensionSpec,
)
from irtxai.study import register_schema


def build_sar_single_pol_schema() -> FeatureSchema:
    """Constructs the Paper 1 single-polarization SAR ship schema (SSDD & HRSID)."""
    features = [
        # Geometry & Orientation
        FeatureSpec(name="seg_area", label=r"Segmentation Area ($\mathrm{px}^2$)", group="geometry", units="px^2"),
        FeatureSpec(name="yolo_input_area", label=r"YOLO Input Area ($800\times 800\;\mathrm{px}^2$)", group="geometry", units="px^2", include_layer2=False),
        FeatureSpec(name="bbox_fill_ratio", label="HBB Foreground Fill Ratio", group="geometry"),
        FeatureSpec(name="rotated_bbox_aspect", label="Oriented Aspect Ratio ($L/W$)", group="geometry"),
        FeatureSpec(name="obliqueness_sin2phi", label=r"Obliqueness ($|\sin 2\phi|$)", group="geometry"),
        FeatureSpec(name="hv_alignment_cos2phi", label=r"Axis Alignment ($\cos 2\phi$)", group="geometry", include_layer2=False),
        FeatureSpec(name="dist_to_edge_px", label="Distance to Edge (px)", group="geometry", units="px"),
        # Radiometrics & Speckle Physics
        FeatureSpec(name="seg_CNR", label="CFAR Contrast-to-Noise (CNR)", group="radiometrics"),
        FeatureSpec(name="seg_SCR", label="Signal-to-Clutter Ratio (dB)", group="radiometrics", units="dB", include_layer2=False),
        FeatureSpec(name="bbox_bg_variance", label=r"Background Speckle Var.\ ($\sigma_{\mathrm{bg}}^2$)", group="radiometrics"),
        FeatureSpec(name="bg_cv", label=r"Background Texture ($\mathrm{CV}_{\mathrm{bg}}$)", group="radiometrics"),
        FeatureSpec(name="bg_p95_to_target_mean", label=r"Peak Clutter ($P_{95,\mathrm{bg}}/\mu_{\mathrm{tgt}}$)", group="radiometrics"),
        FeatureSpec(name="target_cv", label=r"Target Fragmentation ($\mathrm{CV}_{\mathrm{tgt}}$)", group="radiometrics"),
        FeatureSpec(name="sidelobe_cross_ratio", label="Sidelobe Cross Ratio (+/×)", group="radiometrics"),
        # Spatial Context & Crowding
        FeatureSpec(name="local_crowding_index", label=r"Local Crowding ($\sum e^{-d/64}$)", group="context"),
        FeatureSpec(name="neighbors_within_64px", label="Neighbors Within 64 px", group="context", include_layer2=False),
        FeatureSpec(name="nearest_neighbor_px", label=r"Nearest Neighbor Dist.\ (px)", group="context", units="px", positive_only=True, include_layer2=False),
        FeatureSpec(name="max_neighbor_iou", label="Max Neighbor Box IoU", group="context"),
        FeatureSpec(name="image_target_count", label="Targets in Image", group="context", include_layer2=False),
        FeatureSpec(name="is_inshore", label="Inshore / Coastal Indicator", group="context", is_binary=True),
    ]

    regimes = [
        RegimeDimensionSpec(
            name="Target Scale (YOLO FPN Strides)",
            min_bin_count=10,
            bins=[
                RegimeBinSpec(label="Tiny (<256 px²; <16²)", all_of=[RegimeCondition(column="seg_area", op="lt", value=256.0)]),
                RegimeBinSpec(label="Small (256–1024 px²; 16²–32²)", all_of=[RegimeCondition(column="seg_area", op="between", value=256.0, value_hi=1024.0)]),
                RegimeBinSpec(label="Medium (1024–4096 px²; 32²–64²)", all_of=[RegimeCondition(column="seg_area", op="between", value=1024.0, value_hi=4096.0)]),
                RegimeBinSpec(label="Large (>4096 px²; >64²)", all_of=[RegimeCondition(column="seg_area", op="ge", value=4096.0)]),
            ],
        ),
        RegimeDimensionSpec(
            name="Local Spatial Crowding (Kernel)",
            min_bin_count=10,
            bins=[
                RegimeBinSpec(label="Isolated (C = 0)", all_of=[RegimeCondition(column="local_crowding_index", op="le", value=1e-6)]),
                RegimeBinSpec(label="Sparse (0 < C <= 0.5)", all_of=[RegimeCondition(column="local_crowding_index", op="between", value=1e-6, value_hi=0.5, inclusive_lo=False, inclusive_hi=True)]),
                RegimeBinSpec(label="Moderate (0.5 < C <= 2.0)", all_of=[RegimeCondition(column="local_crowding_index", op="between", value=0.5, value_hi=2.0, inclusive_lo=False, inclusive_hi=True)]),
                RegimeBinSpec(label="Dense Crowd (C > 2.0)", all_of=[RegimeCondition(column="local_crowding_index", op="gt", value=2.0)]),
            ],
        ),
        RegimeDimensionSpec(
            name="CFAR Contrast-to-Noise (CNR)",
            min_bin_count=10,
            bins=[
                RegimeBinSpec(label="Sub-CFAR Low (<3.0)", all_of=[RegimeCondition(column="seg_CNR", op="lt", value=3.0)]),
                RegimeBinSpec(label="Moderate (3.0–8.0)", all_of=[RegimeCondition(column="seg_CNR", op="between", value=3.0, value_hi=8.0, inclusive_hi=True)]),
                RegimeBinSpec(label="High Contrast (>8.0)", all_of=[RegimeCondition(column="seg_CNR", op="gt", value=8.0)]),
            ],
        ),
        RegimeDimensionSpec(
            name="OS-CFAR Peak Clutter Confuser (P95/μ)",
            min_bin_count=10,
            bins=[
                RegimeBinSpec(label="Clean Background (<0.50)", all_of=[RegimeCondition(column="bg_p95_to_target_mean", op="lt", value=0.50)]),
                RegimeBinSpec(label="Moderate Clutter (0.50–0.90)", all_of=[RegimeCondition(column="bg_p95_to_target_mean", op="between", value=0.50, value_hi=0.90)]),
                RegimeBinSpec(label="Bright Confuser (>=0.90)", all_of=[RegimeCondition(column="bg_p95_to_target_mean", op="ge", value=0.90)]),
            ],
        ),
        RegimeDimensionSpec(
            name="Cardinal Sidelobe Spillover (+/×)",
            min_bin_count=10,
            bins=[
                RegimeBinSpec(label="No Sidelobe (<1.10)", all_of=[RegimeCondition(column="sidelobe_cross_ratio", op="lt", value=1.10)]),
                RegimeBinSpec(label="Moderate Cross (1.10–1.50)", all_of=[RegimeCondition(column="sidelobe_cross_ratio", op="between", value=1.10, value_hi=1.50, inclusive_hi=True)]),
                RegimeBinSpec(label="Strong Sidelobe (>1.50)", all_of=[RegimeCondition(column="sidelobe_cross_ratio", op="gt", value=1.50)]),
            ],
        ),
        RegimeDimensionSpec(
            name="Hull Aspect Ratio (L/W)",
            min_bin_count=10,
            bins=[
                RegimeBinSpec(label="Compact (<2.0)", all_of=[RegimeCondition(column="rotated_bbox_aspect", op="lt", value=2.0)]),
                RegimeBinSpec(label="Standard Hull (2.0–4.0)", all_of=[RegimeCondition(column="rotated_bbox_aspect", op="between", value=2.0, value_hi=4.0, inclusive_hi=True)]),
                RegimeBinSpec(label="Elongated (>4.0)", all_of=[RegimeCondition(column="rotated_bbox_aspect", op="gt", value=4.0)]),
            ],
        ),
        RegimeDimensionSpec(
            name="Orientation Obliqueness |sin 2φ|",
            min_bin_count=10,
            bins=[
                RegimeBinSpec(label="Axis-Aligned (<0.35)", all_of=[RegimeCondition(column="obliqueness_sin2phi", op="lt", value=0.35)]),
                RegimeBinSpec(label="Intermediate (0.35–0.85)", all_of=[RegimeCondition(column="obliqueness_sin2phi", op="between", value=0.35, value_hi=0.85, inclusive_hi=True)]),
                RegimeBinSpec(label="Diagonal (>0.85)", all_of=[RegimeCondition(column="obliqueness_sin2phi", op="gt", value=0.85)]),
            ],
        ),
        RegimeDimensionSpec(
            name="Scene Context (Inshore vs. Offshore)",
            min_bin_count=10,
            bins=[
                RegimeBinSpec(label="Offshore", all_of=[RegimeCondition(column="location_type", op="eq", value="offshore")]),
                RegimeBinSpec(label="Inshore", all_of=[RegimeCondition(column="location_type", op="eq", value="inshore")]),
            ],
        ),
    ]

    return FeatureSchema(
        name="sar_single_pol",
        domain="sar",
        id_col="id",
        split_col="split",
        features=features,
        regimes=regimes,
        dif_pdp_features=[
            "seg_area",
            "local_crowding_index",
            "seg_CNR",
            "bg_p95_to_target_mean",
            "rotated_bbox_aspect",
            "obliqueness_sin2phi",
            "sidelobe_cross_ratio",
            "bbox_bg_variance",
            "bbox_fill_ratio",
        ],
    )


def build_ossdd_dual_pol_schema() -> FeatureSchema:
    """Constructs the dual-polarization Sentinel-1 SAR ship schema (OSSDD, 512x512)."""
    features = [
        # Scale & Bright-Core Morphology
        FeatureSpec(name="yolo_input_area", label=r"YOLO Input Area ($512\times 512\;\mathrm{px}^2$)", group="geometry", units="px^2"),
        FeatureSpec(name="core_area", label=r"Bright-Core Area ($\mathrm{px}^2$)", group="geometry", units="px^2", include_layer2=False),
        FeatureSpec(name="core_fill_ratio", label="Bright-Core Fill Ratio", group="geometry"),
        FeatureSpec(name="target_l", label="Estimated Hull Length $L$ (px)", group="geometry", units="px", include_layer2=False),
        FeatureSpec(name="target_w", label="Estimated Hull Width $W$ (px)", group="geometry", units="px", include_layer2=False),
        FeatureSpec(name="bbox_aspect", label="HBB Aspect Ratio", group="geometry", include_layer2=False),
        FeatureSpec(name="rotated_bbox_aspect", label="Core Aspect Ratio ($L/W$)", group="geometry"),
        FeatureSpec(name="obliqueness_sin2phi", label=r"Obliqueness ($|\sin 2\phi|$)", group="geometry"),
        FeatureSpec(name="hv_alignment_cos2phi", label=r"Axis Alignment ($\cos 2\phi$)", group="geometry", include_layer2=False),
        FeatureSpec(name="dist_to_edge_px", label="Distance to Edge (px)", group="geometry", units="px"),
        # Radiometrics & Speckle Physics
        FeatureSpec(name="core_CNR", label="Bright-Core CFAR CNR", group="radiometrics"),
        FeatureSpec(name="bbox_CNR", label="Full-BBox CFAR CNR", group="radiometrics", include_layer2=False),
        FeatureSpec(name="core_SCR", label="Bright-Core SCR (dB)", group="radiometrics", units="dB", include_layer2=False),
        FeatureSpec(name="bbox_core_CNR", label="In-Box Core-vs.-Bg CNR", group="radiometrics", include_layer2=False),
        FeatureSpec(name="bbox_bg_variance", label=r"Background Speckle Var.\ ($\sigma_{\mathrm{bg}}^2$)", group="radiometrics"),
        FeatureSpec(name="bg_cv", label=r"Background Texture ($\mathrm{CV}_{\mathrm{bg}}$)", group="radiometrics"),
        FeatureSpec(name="bg_p95_to_target_mean", label=r"Peak Clutter ($P_{95,\mathrm{bg}}/\mu_{\mathrm{core}}$)", group="radiometrics"),
        FeatureSpec(name="core_variance", label=r"Core Scatterer Var.\ ($\sigma_{\mathrm{core}}^2$)", group="radiometrics"),
        FeatureSpec(name="core_cv", label=r"Target Fragmentation ($\mathrm{CV}_{\mathrm{core}}$)", group="radiometrics"),
        FeatureSpec(name="sidelobe_cross_ratio", label="Sidelobe Cross Ratio (+/×)", group="radiometrics"),
        # Dual-Polarization Radiometrics (Sentinel-1 VV / VH)
        FeatureSpec(name="ch0_core_cnr", label="Co-Pol Band 0 (VV) Core CNR", group="polarimetry"),
        FeatureSpec(name="ch1_core_cnr", label="Cross-Pol Band 1 (VH) Core CNR", group="polarimetry"),
        FeatureSpec(name="ch2_core_cnr", label="Composite Band 2 Core CNR", group="polarimetry", include_layer2=False),
        FeatureSpec(name="pol_ch0_to_ch1_ratio", label="Dual-Pol Target Ratio (VV/VH)", group="polarimetry"),
        FeatureSpec(name="pol_bg_ch0_to_ch1_ratio", label="Dual-Pol Bg Ratio (VV/VH)", group="polarimetry", include_layer2=False),
        FeatureSpec(name="pol_ch0_minus_ch1_cnr", label=r"Dual-Pol CNR Diff.\ ($\mathrm{CNR}_{\mathrm{VV}} - \mathrm{CNR}_{\mathrm{VH}}$)", group="polarimetry"),
        # Spatial Context & Crowding
        FeatureSpec(name="local_crowding_index", label=r"Local Crowding ($\sum e^{-d/64}$)", group="context"),
        FeatureSpec(name="neighbors_within_64px", label="Neighbors Within 64 px", group="context", include_layer2=False),
        FeatureSpec(name="nearest_neighbor_px", label=r"Nearest Neighbor Dist.\ (px)", group="context", units="px", positive_only=True, include_layer2=False),
        FeatureSpec(name="max_neighbor_iou", label="Max Neighbor Box IoU", group="context"),
        FeatureSpec(name="image_target_count", label="Targets in Chip", group="context", include_layer2=False),
        FeatureSpec(name="is_land_scene", label="Land / Coastal Scene", group="context", is_binary=True),
    ]

    regimes = [
        RegimeDimensionSpec(
            name="Target Scale (512×512 FPN Strides)",
            min_bin_count=10,
            bins=[
                RegimeBinSpec(label="Tiny (<256 px²; <16²)", all_of=[RegimeCondition(column="yolo_input_area", op="lt", value=256.0)]),
                RegimeBinSpec(label="Small (256–1024 px²; 16²–32²)", all_of=[RegimeCondition(column="yolo_input_area", op="between", value=256.0, value_hi=1024.0)]),
                RegimeBinSpec(label="Medium (1024–4096 px²; 32²–64²)", all_of=[RegimeCondition(column="yolo_input_area", op="between", value=1024.0, value_hi=4096.0)]),
                RegimeBinSpec(label="Large (>4096 px²; >64²)", all_of=[RegimeCondition(column="yolo_input_area", op="ge", value=4096.0)]),
            ],
        ),
        RegimeDimensionSpec(
            name="Bright-Core Fill Ratio",
            min_bin_count=10,
            bins=[
                RegimeBinSpec(label="Clutter-Heavy Box (<0.25)", all_of=[RegimeCondition(column="core_fill_ratio", op="lt", value=0.25)]),
                RegimeBinSpec(label="Moderate Core (0.25–0.50)", all_of=[RegimeCondition(column="core_fill_ratio", op="between", value=0.25, value_hi=0.50, inclusive_hi=True)]),
                RegimeBinSpec(label="Dense Core Fill (>0.50)", all_of=[RegimeCondition(column="core_fill_ratio", op="gt", value=0.50)]),
            ],
        ),
        RegimeDimensionSpec(
            name="Local Spatial Crowding (Kernel)",
            min_bin_count=10,
            bins=[
                RegimeBinSpec(label="Isolated (C = 0)", all_of=[RegimeCondition(column="local_crowding_index", op="le", value=1e-6)]),
                RegimeBinSpec(label="Sparse (0 < C <= 0.5)", all_of=[RegimeCondition(column="local_crowding_index", op="between", value=1e-6, value_hi=0.5, inclusive_lo=False, inclusive_hi=True)]),
                RegimeBinSpec(label="Moderate (0.5 < C <= 2.0)", all_of=[RegimeCondition(column="local_crowding_index", op="between", value=0.5, value_hi=2.0, inclusive_lo=False, inclusive_hi=True)]),
                RegimeBinSpec(label="Dense Crowd (C > 2.0)", all_of=[RegimeCondition(column="local_crowding_index", op="gt", value=2.0)]),
            ],
        ),
        RegimeDimensionSpec(
            name="Pairwise Proximity (NMS Conflict)",
            min_bin_count=10,
            bins=[
                RegimeBinSpec(
                    label="NMS-Conflict (<32 px)",
                    all_of=[
                        RegimeCondition(column="nearest_neighbor_px", op="gt", value=0.0),
                        RegimeCondition(column="nearest_neighbor_px", op="lt", value=32.0),
                    ],
                ),
                RegimeBinSpec(
                    label="Clustered (32–80 px)",
                    all_of=[RegimeCondition(column="nearest_neighbor_px", op="between", value=32.0, value_hi=80.0, inclusive_hi=True)],
                ),
                RegimeBinSpec(
                    label="Isolated (>80 px / Alone)",
                    any_of=[
                        RegimeCondition(column="nearest_neighbor_px", op="gt", value=80.0),
                        RegimeCondition(column="nearest_neighbor_px", op="le", value=0.0),
                    ],
                ),
            ],
        ),
        RegimeDimensionSpec(
            name="Bright-Core CFAR CNR",
            min_bin_count=10,
            bins=[
                RegimeBinSpec(label="Sub-CFAR Low (<3.0)", all_of=[RegimeCondition(column="core_CNR", op="lt", value=3.0)]),
                RegimeBinSpec(label="Moderate (3.0–8.0)", all_of=[RegimeCondition(column="core_CNR", op="between", value=3.0, value_hi=8.0, inclusive_hi=True)]),
                RegimeBinSpec(label="High Contrast (>8.0)", all_of=[RegimeCondition(column="core_CNR", op="gt", value=8.0)]),
            ],
        ),
        RegimeDimensionSpec(
            name="OS-CFAR Peak Clutter Confuser (P95/μ)",
            min_bin_count=10,
            bins=[
                RegimeBinSpec(label="Clean Background (<0.50)", all_of=[RegimeCondition(column="bg_p95_to_target_mean", op="lt", value=0.50)]),
                RegimeBinSpec(label="Moderate Clutter (0.50–0.90)", all_of=[RegimeCondition(column="bg_p95_to_target_mean", op="between", value=0.50, value_hi=0.90)]),
                RegimeBinSpec(label="Bright Confuser (>=0.90)", all_of=[RegimeCondition(column="bg_p95_to_target_mean", op="ge", value=0.90)]),
            ],
        ),
        RegimeDimensionSpec(
            name="Core Aspect Ratio (L/W)",
            min_bin_count=10,
            bins=[
                RegimeBinSpec(label="Compact (<2.0)", all_of=[RegimeCondition(column="rotated_bbox_aspect", op="lt", value=2.0)]),
                RegimeBinSpec(label="Standard Hull (2.0–4.0)", all_of=[RegimeCondition(column="rotated_bbox_aspect", op="between", value=2.0, value_hi=4.0, inclusive_hi=True)]),
                RegimeBinSpec(label="Elongated (>4.0)", all_of=[RegimeCondition(column="rotated_bbox_aspect", op="gt", value=4.0)]),
            ],
        ),
        RegimeDimensionSpec(
            name="Orientation Obliqueness |sin 2φ|",
            min_bin_count=10,
            bins=[
                RegimeBinSpec(label="Axis-Aligned (<0.35)", all_of=[RegimeCondition(column="obliqueness_sin2phi", op="lt", value=0.35)]),
                RegimeBinSpec(label="Intermediate (0.35–0.85)", all_of=[RegimeCondition(column="obliqueness_sin2phi", op="between", value=0.35, value_hi=0.85, inclusive_hi=True)]),
                RegimeBinSpec(label="Diagonal (>0.85)", all_of=[RegimeCondition(column="obliqueness_sin2phi", op="gt", value=0.85)]),
            ],
        ),
        RegimeDimensionSpec(
            name="Dual-Pol Channel Contrast Dominance",
            min_bin_count=10,
            bins=[
                RegimeBinSpec(label="VH-Dominant (Bottom 33%)", all_of=[RegimeCondition(column="pol_ch0_minus_ch1_cnr", op="quantile_le", value=0.333)]),
                RegimeBinSpec(label="Balanced Pol (Mid 33%)", all_of=[RegimeCondition(column="pol_ch0_minus_ch1_cnr", op="quantile_between", value=0.333, value_hi=0.667, inclusive_lo=False, inclusive_hi=True)]),
                RegimeBinSpec(label="VV-Heavy (Top 33%)", all_of=[RegimeCondition(column="pol_ch0_minus_ch1_cnr", op="quantile_ge", value=0.667)]),
            ],
        ),
        RegimeDimensionSpec(
            name="Scene Context (OSSDD Metadata)",
            min_bin_count=10,
            bins=[
                RegimeBinSpec(label="Water / Offshore", all_of=[RegimeCondition(column="is_land_scene", op="eq", value=0)]),
                RegimeBinSpec(label="Land / Coastal", all_of=[RegimeCondition(column="is_land_scene", op="eq", value=1)]),
            ],
        ),
    ]

    return FeatureSchema(
        name="ossdd_dual_pol",
        domain="sar_dual_pol",
        id_col="id",
        split_col="split",
        features=features,
        regimes=regimes,
        dif_pdp_features=[
            "yolo_input_area",
            "ch1_core_cnr",
            "obliqueness_sin2phi",
            "bg_p95_to_target_mean",
            "dist_to_edge_px",
            "rotated_bbox_aspect",
            "core_fill_ratio",
            "pol_ch0_to_ch1_ratio",
            "local_crowding_index",
        ],
    )


SAR_SINGLE_POL_SCHEMA: FeatureSchema = build_sar_single_pol_schema()
OSSDD_DUAL_POL_SCHEMA: FeatureSchema = build_ossdd_dual_pol_schema()


def register_sar_schemas() -> None:
    """Registers all built-in SAR schemas in ``irtxai.study``."""
    for alias in ("sar_single_pol", "ssdd", "hrsid"):
        register_schema(SAR_SINGLE_POL_SCHEMA, name=alias, overwrite=True)
    for alias in ("ossdd_dual_pol", "ossdd", "sar_dual_pol"):
        register_schema(OSSDD_DUAL_POL_SCHEMA, name=alias, overwrite=True)


register_sar_schemas()
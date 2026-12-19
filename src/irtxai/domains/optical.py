"""Built-in optical RGB object detection ``FeatureSchema`` presets for ``irtxai``.

Provides validated, YAML-serializable schemas for:
  - ``COCO_PERSON_SCHEMA``: Five-pillar optical, 17-keypoint pose/occlusion, CIE-LAB
    color/camouflage, Laplacian focus/bokeh, and 79-class inter-object occlusion schema.
  - ``COCO_OBJECT_ZOO_SCHEMA``: Class-agnostic 4-pillar optical schema for multi-class
    pretrained model zoos (e.g., MS COCO 80-Class Model Zoo across CNN, NMS-free YOLO,
    Two-Stage R-CNN, and DETR/ViT detectors).

Pure Pydantic v2 definitions — zero OpenCV/pycocotools runtime dependency.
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


def _shared_optical_core_features() -> list[FeatureSpec]:
    """Four universal optical RGB feature pillars shared by single- and multi-class detection."""
    return [
        # Pillar 1: Scale, Geometry, Truncation & Mask Fragmentation
        FeatureSpec(name="yolo_input_area", label=r"Input Area ($640\times 640\;\mathrm{px}^2$)", group="geometry", units="px^2"),
        FeatureSpec(name="rel_area_frac", label="Relative Image Area Frac.", group="geometry", include_layer2=False),
        FeatureSpec(name="bbox_aspect", label="BBox Aspect Ratio ($H/W$)", group="geometry"),
        FeatureSpec(name="bbox_fill_ratio", label="HBB Foreground Fill Ratio", group="geometry"),
        FeatureSpec(name="mask_concavity", label=r"Mask Concavity ($1 - \mathrm{Solidity}$)", group="geometry"),
        FeatureSpec(name="n_mask_components", label="Disconnected Mask Parts", group="geometry"),
        FeatureSpec(name="dist_to_edge_px", label="Distance to Image Edge (px)", group="geometry", units="px"),
        FeatureSpec(name="is_bottom_cropped", label="Bottom-Cropped Frame Edge", group="geometry", is_binary=True),
        # Pillar 3: CIE-LAB Color, Luminance & Camouflage
        FeatureSpec(name="lab_delta_e", label=r"CIE-LAB Color Contrast ($\Delta E$)", group="color", include_layer2=False),
        FeatureSpec(name="luma_cnr", label=r"Luminance CNR ($|\Delta L^*|/\sigma_{\mathrm{bg}}$)", group="color"),
        FeatureSpec(name="signed_luma_diff", label=r"Signed Luminance Diff.\ ($\Delta L^*$)", group="color", include_layer2=False),
        FeatureSpec(name="chroma_contrast", label=r"Chroma Contrast ($\Delta C_{ab}^*$)", group="color"),
        FeatureSpec(name="color_hist_bhattacharyya", label=r"Color Camouflage Dist.\ (Bhatt.)", group="color"),
        FeatureSpec(name="tgt_luminance_mean", label=r"Target Luminance ($\mu_{L^*}$)", group="color"),
        FeatureSpec(name="tgt_luminance_std", label=r"Target Internal Contrast ($\sigma_{L^*}$)", group="color", include_layer2=False),
        FeatureSpec(name="tgt_saturation_mean", label="Target Color Saturation", group="color"),
        FeatureSpec(name="is_grayscale_img", label="Grayscale / Monochrome Image", group="color", is_binary=True, include_layer2=False),
        # Pillar 4: Camera Focus, Motion Blur, Silhouette Sharpness & Background Clutter
        FeatureSpec(name="boundary_edge_strength", label="Silhouette Edge Strength", group="focus"),
        FeatureSpec(name="tgt_laplacian_var", label="Target Focus (Laplacian Var.)", group="focus"),
        FeatureSpec(name="rel_focus_ratio", label="Relative Focus Ratio (Target/Scene)", group="focus", include_layer2=False),
        FeatureSpec(name="bg_edge_density", label="Background Visual Clutter (Sobel)", group="focus"),
        FeatureSpec(name="bg_color_entropy", label="Background Color Entropy (bits)", group="focus", units="bits"),
        FeatureSpec(name="bg_edge_to_boundary_ratio", label="Bg-to-Silhouette Edge Ratio", group="focus", include_layer2=False),
        # Pillar 5: Spatial Crowding & Inter-Object Occlusion
        FeatureSpec(name="local_crowding_index", label=r"Local Crowding ($\sum e^{-d/64}$)", group="context"),
        FeatureSpec(name="other_obj_overlap_frac", label="Cross-Class Box Occlusion Frac.", group="context"),
        FeatureSpec(name="max_other_obj_iou", label="Max Cross-Class Object IoU", group="context", include_layer2=False),
    ]


def _shared_optical_regimes() -> list[RegimeDimensionSpec]:
    """Universal optical physical and YOLO/DETR scale regimes."""
    return [
        RegimeDimensionSpec(
            name="Target Scale (640×640 FPN Strides)",
            min_bin_count=15,
            bins=[
                RegimeBinSpec(label="Tiny (<256 px²; <16²)", all_of=[RegimeCondition(column="yolo_input_area", op="lt", value=256.0)]),
                RegimeBinSpec(label="Small (256–1024 px²; 16²–32²)", all_of=[RegimeCondition(column="yolo_input_area", op="between", value=256.0, value_hi=1024.0)]),
                RegimeBinSpec(label="Medium (1024–4096 px²; 32²–64²)", all_of=[RegimeCondition(column="yolo_input_area", op="between", value=1024.0, value_hi=4096.0)]),
                RegimeBinSpec(label="Large (4096–16384 px²; 64²–128²)", all_of=[RegimeCondition(column="yolo_input_area", op="between", value=4096.0, value_hi=16384.0)]),
                RegimeBinSpec(label="Close-Up (>16384 px²; >128²)", all_of=[RegimeCondition(column="yolo_input_area", op="ge", value=16384.0)]),
            ],
        ),
        RegimeDimensionSpec(
            name="Cross-Class Object Occlusion",
            min_bin_count=15,
            bins=[
                RegimeBinSpec(label="Unoccluded by Objects (0)", all_of=[RegimeCondition(column="other_obj_overlap_frac", op="le", value=1e-6)]),
                RegimeBinSpec(label="Partial Object Overlap (0–0.50)", all_of=[RegimeCondition(column="other_obj_overlap_frac", op="between", value=1e-6, value_hi=0.50, inclusive_lo=False, inclusive_hi=True)]),
                RegimeBinSpec(label="Heavy Object Occlusion (>0.50)", all_of=[RegimeCondition(column="other_obj_overlap_frac", op="gt", value=0.50)]),
            ],
        ),
        RegimeDimensionSpec(
            name="Silhouette Fragmentation (Mid-Body Cut)",
            min_bin_count=15,
            bins=[
                RegimeBinSpec(label="Intact Single Mask (=1)", all_of=[RegimeCondition(column="n_mask_components", op="le", value=1.0)]),
                RegimeBinSpec(label="Fragmented Mask (>=2 Parts)", all_of=[RegimeCondition(column="n_mask_components", op="ge", value=2.0)]),
            ],
        ),
        RegimeDimensionSpec(
            name="CIE-LAB Color Contrast (Delta E)",
            min_bin_count=15,
            bins=[
                RegimeBinSpec(label="Low Contrast / Camouflaged (<10)", all_of=[RegimeCondition(column="lab_delta_e", op="lt", value=10.0)]),
                RegimeBinSpec(label="Moderate Contrast (10–25)", all_of=[RegimeCondition(column="lab_delta_e", op="between", value=10.0, value_hi=25.0, inclusive_hi=True)]),
                RegimeBinSpec(label="High Color Pop-Out (>25)", all_of=[RegimeCondition(column="lab_delta_e", op="gt", value=25.0)]),
            ],
        ),
        RegimeDimensionSpec(
            name="Target Lighting / Luminance (L*)",
            min_bin_count=15,
            bins=[
                RegimeBinSpec(label="Dark / Shadowed (L* < 25)", all_of=[RegimeCondition(column="tgt_luminance_mean", op="lt", value=25.0)]),
                RegimeBinSpec(label="Normal Lighting (25–65)", all_of=[RegimeCondition(column="tgt_luminance_mean", op="between", value=25.0, value_hi=65.0, inclusive_hi=True)]),
                RegimeBinSpec(label="Bright / Overexposed (L* > 65)", all_of=[RegimeCondition(column="tgt_luminance_mean", op="gt", value=65.0)]),
            ],
        ),
        RegimeDimensionSpec(
            name="Color Mode",
            min_bin_count=15,
            bins=[
                RegimeBinSpec(label="Color RGB Photo", all_of=[RegimeCondition(column="is_grayscale_img", op="lt", value=0.5)]),
                RegimeBinSpec(label="Grayscale / Monochrome", all_of=[RegimeCondition(column="is_grayscale_img", op="ge", value=0.5)]),
            ],
        ),
        RegimeDimensionSpec(
            name="Optical Focus / Bokeh (Laplacian Var.)",
            min_bin_count=15,
            bins=[
                RegimeBinSpec(label="Soft / Blurred / Bokeh (Bottom 20%)", all_of=[RegimeCondition(column="tgt_laplacian_var", op="quantile_le", value=0.20)]),
                RegimeBinSpec(label="Typical Focus (P20–P80)", all_of=[RegimeCondition(column="tgt_laplacian_var", op="quantile_between", value=0.20, value_hi=0.80, inclusive_lo=False, inclusive_hi=False)]),
                RegimeBinSpec(label="Crisp In-Focus (Top 20%)", all_of=[RegimeCondition(column="tgt_laplacian_var", op="quantile_ge", value=0.80)]),
            ],
        ),
        RegimeDimensionSpec(
            name="Background Visual Clutter (Sobel)",
            min_bin_count=15,
            bins=[
                RegimeBinSpec(label="Clean Backdrop (Bottom 25%)", all_of=[RegimeCondition(column="bg_edge_density", op="quantile_le", value=0.25)]),
                RegimeBinSpec(label="Moderate Backdrop (P25–P75)", all_of=[RegimeCondition(column="bg_edge_density", op="quantile_between", value=0.25, value_hi=0.75, inclusive_lo=False, inclusive_hi=False)]),
                RegimeBinSpec(label="High Visual Clutter (Top 25%)", all_of=[RegimeCondition(column="bg_edge_density", op="quantile_ge", value=0.75)]),
            ],
        ),
    ]


def build_coco_person_schema() -> FeatureSchema:
    """Constructs the full 5-pillar MS COCO 2017 ``person`` schema (including 17 keypoints)."""
    person_extras = [
        # Pillar 2: 17-Keypoint Anatomical Pose, Occlusion & Viewpoint
        FeatureSpec(name="body_completeness", label=r"Body Completeness ($N_{\mathrm{vis}}/17$)", group="pose"),
        FeatureSpec(name="n_occluded_kpts", label="Occluded Keypoints", group="pose"),
        FeatureSpec(name="kpt_occlusion_ratio", label="Keypoint Occlusion Ratio", group="pose", include_layer2=False),
        FeatureSpec(name="face_visible", label="Face Visible (Nose/Eyes)", group="pose", is_binary=True),
        FeatureSpec(name="head_visible", label="Head Visible", group="pose", is_binary=True),
        FeatureSpec(name="legs_visible", label="Legs Visible", group="pose", is_binary=True, include_layer2=False),
        FeatureSpec(name="torso_tilt_deg", label=r"Torso Tilt Angle ($^\circ$)", group="pose", units="deg", include_layer2=False),
        FeatureSpec(name="pose_spread_ratio", label="Pose Spread Ratio", group="pose", include_layer2=False),
        # Person-specific crowding & overlap
        FeatureSpec(name="nearest_person_px", label=r"Nearest Person Dist.\ (px)", group="context", units="px", positive_only=True, include_layer2=False),
        FeatureSpec(name="max_person_iou", label="Max Person--Person IoU", group="context"),
        FeatureSpec(name="crowd_box_ioa", label="Crowd Ignore-Box Overlap (IoA)", group="context", include_layer2=False),
    ]

    person_regimes = [
        RegimeDimensionSpec(
            name="Person–Person Overlap (NMS Conflict)",
            min_bin_count=15,
            bins=[
                RegimeBinSpec(label="Isolated (IoU = 0)", all_of=[RegimeCondition(column="max_person_iou", op="le", value=1e-6)]),
                RegimeBinSpec(label="Light Overlap (0 < IoU <= 0.20)", all_of=[RegimeCondition(column="max_person_iou", op="between", value=1e-6, value_hi=0.20, inclusive_lo=False, inclusive_hi=True)]),
                RegimeBinSpec(label="Moderate Overlap (0.20–0.50)", all_of=[RegimeCondition(column="max_person_iou", op="between", value=0.20, value_hi=0.50, inclusive_lo=False, inclusive_hi=True)]),
                RegimeBinSpec(label="Heavy NMS Conflict (IoU > 0.50)", all_of=[RegimeCondition(column="max_person_iou", op="gt", value=0.50)]),
            ],
        ),
        RegimeDimensionSpec(
            name="Anatomical Completeness (17 Keypoints)",
            min_bin_count=15,
            bins=[
                RegimeBinSpec(label="No Keypoints / Distant (0)", all_of=[RegimeCondition(column="n_visible_kpts", op="eq", value=0.0)]),
                RegimeBinSpec(label="Partial / Heavily Occluded (1–6)", all_of=[RegimeCondition(column="n_visible_kpts", op="between", value=1.0, value_hi=6.0, inclusive_hi=True)]),
                RegimeBinSpec(label="Half Body (7–12)", all_of=[RegimeCondition(column="n_visible_kpts", op="between", value=7.0, value_hi=12.0, inclusive_hi=True)]),
                RegimeBinSpec(label="Full Body (13–17)", all_of=[RegimeCondition(column="n_visible_kpts", op="ge", value=13.0)]),
            ],
        ),
        RegimeDimensionSpec(
            name="Viewpoint: Face Visibility",
            min_bin_count=15,
            bins=[
                RegimeBinSpec(label="Face Visible (Nose/Eyes)", all_of=[RegimeCondition(column="face_visible", op="ge", value=0.5)]),
                RegimeBinSpec(label="No Face / Back-Turned", all_of=[RegimeCondition(column="face_visible", op="lt", value=0.5)]),
            ],
        ),
        RegimeDimensionSpec(
            name="Posture: Torso Tilt Angle",
            min_bin_count=15,
            bins=[
                RegimeBinSpec(label="Upright (<25°)", all_of=[RegimeCondition(column="torso_tilt_deg", op="lt", value=25.0)]),
                RegimeBinSpec(label="Angled / Crouched (25°–60°)", all_of=[RegimeCondition(column="torso_tilt_deg", op="between", value=25.0, value_hi=60.0, inclusive_hi=True)]),
                RegimeBinSpec(label="Horizontal / Inverted (>60°)", all_of=[RegimeCondition(column="torso_tilt_deg", op="gt", value=60.0)]),
            ],
        ),
        RegimeDimensionSpec(
            name="Semantic Scene Context",
            min_bin_count=15,
            bins=[
                RegimeBinSpec(label="Sports Scene", all_of=[RegimeCondition(column="has_sports_context", op="ge", value=0.5)]),
                RegimeBinSpec(label="Vehicle / Street Scene", all_of=[RegimeCondition(column="has_vehicle_context", op="ge", value=0.5)]),
                RegimeBinSpec(label="Animal Co-Occurrence", all_of=[RegimeCondition(column="has_animal_context", op="ge", value=0.5)]),
                RegimeBinSpec(label="Indoor Furniture Scene", all_of=[RegimeCondition(column="has_indoor_furniture", op="ge", value=0.5)]),
            ],
        ),
    ]

    return FeatureSchema(
        name="coco_person",
        domain="optical_rgb",
        id_col="id",
        split_col="split",
        features=_shared_optical_core_features() + person_extras,
        regimes=_shared_optical_regimes()[:1] + person_regimes[:4] + _shared_optical_regimes()[1:] + person_regimes[4:],
        dif_pdp_features=[
            "yolo_input_area",
            "body_completeness",
            "max_person_iou",
            "local_crowding_index",
            "other_obj_overlap_frac",
            "luma_cnr",
            "color_hist_bhattacharyya",
            "boundary_edge_strength",
            "bg_edge_density",
        ],
    )


def build_coco_object_zoo_schema() -> FeatureSchema:
    """Constructs the class-agnostic 4-pillar optical schema for the COCO 80-Class Model Zoo."""
    zoo_extras = [
        FeatureSpec(name="nearest_same_class_px", label=r"Nearest Same-Class Dist.\ (px)", group="context", units="px", positive_only=True, include_layer2=False),
        FeatureSpec(name="max_same_class_iou", label="Max Same-Class Box IoU", group="context"),
        FeatureSpec(name="image_object_count", label="Total Objects in Image", group="context", include_layer2=False),
    ]

    zoo_overlap_regime = RegimeDimensionSpec(
        name="Same-Class Overlap (NMS Conflict)",
        min_bin_count=20,
        bins=[
            RegimeBinSpec(label="Isolated (IoU = 0)", all_of=[RegimeCondition(column="max_same_class_iou", op="le", value=1e-6)]),
            RegimeBinSpec(label="Light Overlap (0 < IoU <= 0.20)", all_of=[RegimeCondition(column="max_same_class_iou", op="between", value=1e-6, value_hi=0.20, inclusive_lo=False, inclusive_hi=True)]),
            RegimeBinSpec(label="Moderate Overlap (0.20–0.50)", all_of=[RegimeCondition(column="max_same_class_iou", op="between", value=0.20, value_hi=0.50, inclusive_lo=False, inclusive_hi=True)]),
            RegimeBinSpec(label="Heavy NMS Conflict (IoU > 0.50)", all_of=[RegimeCondition(column="max_same_class_iou", op="gt", value=0.50)]),
        ],
    )

    return FeatureSchema(
        name="coco_object_zoo",
        domain="optical_rgb",
        id_col="id",
        split_col="split",
        features=_shared_optical_core_features() + zoo_extras,
        regimes=_shared_optical_regimes()[:1] + [zoo_overlap_regime] + _shared_optical_regimes()[1:],
        dif_pdp_features=[
            "yolo_input_area",
            "max_same_class_iou",
            "other_obj_overlap_frac",
            "local_crowding_index",
            "luma_cnr",
            "color_hist_bhattacharyya",
            "boundary_edge_strength",
            "tgt_laplacian_var",
            "bg_edge_density",
        ],
    )


COCO_PERSON_SCHEMA: FeatureSchema = build_coco_person_schema()
COCO_OBJECT_ZOO_SCHEMA: FeatureSchema = build_coco_object_zoo_schema()


def register_optical_schemas() -> None:
    """Registers all built-in optical schemas in ``irtxai.study``."""
    for alias in ("coco_person", "optical_person"):
        register_schema(COCO_PERSON_SCHEMA, name=alias, overwrite=True)
    for alias in ("coco_object_zoo", "coco_80", "optical_object_zoo"):
        register_schema(COCO_OBJECT_ZOO_SCHEMA, name=alias, overwrite=True)


register_optical_schemas()
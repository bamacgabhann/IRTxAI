"""Built-in multispectral Earth Observation ``FeatureSchema`` presets for ``irtxai``.

Provides ``HLS_BURN_SCARS_SCHEMA`` for 6-band Harmonized Landsat Sentinel-2 (HLS:
Blue, Green, Red, NIR, SWIR1, SWIR2) wildfire burn-scar semantic segmentation across
CONUS (``ibm-nasa-geospatial/hls_burn_scars``), Europe (``CEMS-HLS``), and boreal
Alaska wildfires.

Designed for stratified spectral superpixel or connected burn-patch IRT items, covering
five physically grounded Earth Observation covariate pillars:
  1. Burn Severity & Spectral Indices (NBR, NDVI, MIRBI, SWIR2/SWIR1, NDWI water confuser)
  2. Local Figure-Ground Spectral Contrast & Dark Water/Shadow Confusers
  3. Burn-Patch Geometry, Perimeter Complexity & Core-vs.-Edge Status
  4. Atmospheric Smoke/Haze & Illumination Proxies
  5. Biome, Scene Complexity & Geographic Region Context

Pure Pydantic v2 definitions — zero Rasterio/GDAL runtime dependency.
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


def build_hls_burn_scars_schema() -> FeatureSchema:
    """Constructs the 5-pillar 6-band HLS Burn Scars Explanatory IRT schema."""
    features = [
        # Pillar 1: Burn Severity & Multispectral Indices (Blue, Green, Red, NIR, SWIR1, SWIR2)
        FeatureSpec(name="nbr_mean", label=r"Normalized Burn Ratio ($\mathrm{NBR}$)", group="spectral_indices"),
        FeatureSpec(name="nbr_p10", label=r"Peak Burn Severity ($\mathrm{NBR}_{P10}$)", group="spectral_indices", include_layer2=False),
        FeatureSpec(name="ndvi_mean", label=r"Vegetation Index ($\mathrm{NDVI}$)", group="spectral_indices"),
        FeatureSpec(name="mirbi_mean", label=r"Mid-IR Burn Index ($\mathrm{MIRBI}$)", group="spectral_indices"),
        FeatureSpec(name="ndwi_mean", label=r"Water Index ($\mathrm{NDWI}$; Confuser)", group="spectral_indices"),
        FeatureSpec(name="swir2_mean", label=r"SWIR2 Reflectance ($2.2\,\mu\mathrm{m}$)", group="spectral_indices"),
        FeatureSpec(name="swir_ratio", label=r"SWIR Ratio ($\mathrm{SWIR2}/\mathrm{SWIR1}$)", group="spectral_indices"),
        FeatureSpec(name="nir_mean", label=r"NIR Reflectance ($0.86\,\mu\mathrm{m}$)", group="spectral_indices", include_layer2=False),
        # Pillar 2: Local Spectral Contrast & Dark-Target Confusers (Patch vs. Surrounding Ring)
        FeatureSpec(name="nbr_contrast_cnr", label=r"Local NBR Contrast ($\mathrm{CNR}_{\mathrm{NBR}}$)", group="spectral_contrast"),
        FeatureSpec(name="swir2_contrast_cnr", label=r"Local SWIR2 Contrast ($\mathrm{CNR}_{\mathrm{SWIR2}}$)", group="spectral_contrast"),
        FeatureSpec(name="spectral_l2_contrast", label="6-Band Spectral Contrast ($L_2$)", group="spectral_contrast"),
        FeatureSpec(name="bg_nbr_std", label=r"Background Spectral Heterogeneity ($\sigma_{\mathrm{NBR,bg}}$)", group="spectral_contrast"),
        FeatureSpec(name="bg_dark_confuser_p10", label=r"Background Dark Confuser ($\mathrm{NBR}_{P10,\mathrm{bg}}$)", group="spectral_contrast"),
        FeatureSpec(name="tgt_nbr_std", label=r"Internal Burn Heterogeneity ($\sigma_{\mathrm{NBR,tgt}}$)", group="spectral_contrast"),
        # Pillar 3: Burn-Patch Geometry, Perimeter Complexity & Mixed-Edge Structure
        FeatureSpec(name="patch_area_px", label=r"Parent Burn-Scar Area ($\mathrm{px}^2$)", group="geometry", units="px^2"),
        FeatureSpec(name="superpixel_area_px", label=r"Superpixel Item Area ($\mathrm{px}^2$)", group="geometry", units="px^2", include_layer2=False),
        FeatureSpec(name="perimeter_area_ratio", label="Perimeter-to-Area Complexity", group="geometry"),
        FeatureSpec(name="patch_solidity", label="Burn-Patch Convex Solidity", group="geometry"),
        FeatureSpec(name="burn_fraction", label="Superpixel GT Burn Fraction", group="geometry"),
        FeatureSpec(name="is_perimeter_edge", label="Fire-Perimeter Boundary Item", group="geometry", is_binary=True),
        FeatureSpec(name="dist_to_fire_edge_px", label="Distance to Fire Perimeter (px)", group="geometry", units="px"),
        FeatureSpec(name="dist_to_tile_edge_px", label="Distance to Chip Border (px)", group="geometry", units="px"),
        # Pillar 4: Atmospheric Smoke/Haze & Illumination Proxies
        FeatureSpec(name="blue_haze_mean", label="Blue-Band Smoke / Haze Proxy", group="atmosphere"),
        FeatureSpec(name="visible_albedo_mean", label="Visible Brightness / Albedo", group="atmosphere"),
        FeatureSpec(name="dark_shadow_frac", label="Low-Albedo Shadow / Water Frac.", group="atmosphere"),
        # Pillar 5: Landscape & Regional Context
        FeatureSpec(name="tile_burn_coverage", label="Tile Total Burn Fraction", group="context"),
        FeatureSpec(name="tile_burn_patch_count", label="Burn Patches in Tile", group="context", include_layer2=False),
        FeatureSpec(name="is_boreal_biome", label="Boreal / High-Latitude Region", group="context", is_binary=True),
    ]

    regimes = [
        RegimeDimensionSpec(
            name="Parent Burn-Scar Scale (30 m HLS Pixels)",
            min_bin_count=15,
            bins=[
                RegimeBinSpec(label="Small Patch (<256 px; <23 ha)", all_of=[RegimeCondition(column="patch_area_px", op="lt", value=256.0)]),
                RegimeBinSpec(label="Medium Patch (256–2500 px; 23–225 ha)", all_of=[RegimeCondition(column="patch_area_px", op="between", value=256.0, value_hi=2500.0)]),
                RegimeBinSpec(label="Large Scar (2500–25000 px)", all_of=[RegimeCondition(column="patch_area_px", op="between", value=2500.0, value_hi=25000.0)]),
                RegimeBinSpec(label="Megafire Core (>25000 px)", all_of=[RegimeCondition(column="patch_area_px", op="ge", value=25000.0)]),
            ],
        ),
        RegimeDimensionSpec(
            name="Spectral Burn Severity (Post-Fire NBR)",
            min_bin_count=15,
            bins=[
                RegimeBinSpec(label="High Severity (NBR < -0.25)", all_of=[RegimeCondition(column="nbr_mean", op="lt", value=-0.25)]),
                RegimeBinSpec(label="Moderate Severity (-0.25 to 0.05)", all_of=[RegimeCondition(column="nbr_mean", op="between", value=-0.25, value_hi=0.05, inclusive_hi=True)]),
                RegimeBinSpec(label="Low / Regrowth Severity (NBR > 0.05)", all_of=[RegimeCondition(column="nbr_mean", op="gt", value=0.05)]),
            ],
        ),
        RegimeDimensionSpec(
            name="Fire Morphology (Core vs. Perimeter)",
            min_bin_count=15,
            bins=[
                RegimeBinSpec(label="Burn Core Interior", all_of=[RegimeCondition(column="is_perimeter_edge", op="lt", value=0.5)]),
                RegimeBinSpec(label="Fire Perimeter / Mixed Edge", all_of=[RegimeCondition(column="is_perimeter_edge", op="ge", value=0.5)]),
            ],
        ),
        RegimeDimensionSpec(
            name="Local NBR Spectral Contrast (CNR)",
            min_bin_count=15,
            bins=[
                RegimeBinSpec(label="Weak Spectral Contrast (<1.5)", all_of=[RegimeCondition(column="nbr_contrast_cnr", op="lt", value=1.5)]),
                RegimeBinSpec(label="Moderate Contrast (1.5–4.0)", all_of=[RegimeCondition(column="nbr_contrast_cnr", op="between", value=1.5, value_hi=4.0, inclusive_hi=True)]),
                RegimeBinSpec(label="Sharp Spectral Edge (>4.0)", all_of=[RegimeCondition(column="nbr_contrast_cnr", op="gt", value=4.0)]),
            ],
        ),
        RegimeDimensionSpec(
            name="Water / Dark-Shadow Confuser Proximity",
            min_bin_count=15,
            bins=[
                RegimeBinSpec(label="Dry Non-Water Surround (NDWI < -0.10)", all_of=[RegimeCondition(column="ndwi_mean", op="lt", value=-0.10)]),
                RegimeBinSpec(label="Moist / Wetland Transition (-0.10–0.10)", all_of=[RegimeCondition(column="ndwi_mean", op="between", value=-0.10, value_hi=0.10, inclusive_hi=True)]),
                RegimeBinSpec(label="Water / Wet-Peat Confuser (NDWI > 0.10)", all_of=[RegimeCondition(column="ndwi_mean", op="gt", value=0.10)]),
            ],
        ),
        RegimeDimensionSpec(
            name="Atmospheric Smoke / Haze (Blue Band)",
            min_bin_count=15,
            bins=[
                RegimeBinSpec(label="Clear Atmosphere (Bottom 50%)", all_of=[RegimeCondition(column="blue_haze_mean", op="quantile_le", value=0.50)]),
                RegimeBinSpec(label="Moderate Haze (P50–P85)", all_of=[RegimeCondition(column="blue_haze_mean", op="quantile_between", value=0.50, value_hi=0.85, inclusive_lo=False, inclusive_hi=False)]),
                RegimeBinSpec(label="Smoky / Hazy Tile (Top 15%)", all_of=[RegimeCondition(column="blue_haze_mean", op="quantile_ge", value=0.85)]),
            ],
        ),
        RegimeDimensionSpec(
            name="Patch Boundary Complexity",
            min_bin_count=15,
            bins=[
                RegimeBinSpec(label="Compact Scar (Bottom 33%)", all_of=[RegimeCondition(column="perimeter_area_ratio", op="quantile_le", value=0.333)]),
                RegimeBinSpec(label="Irregular Scar (Mid 33%)", all_of=[RegimeCondition(column="perimeter_area_ratio", op="quantile_between", value=0.333, value_hi=0.667, inclusive_lo=False, inclusive_hi=True)]),
                RegimeBinSpec(label="Fragmented / Dendritic (Top 33%)", all_of=[RegimeCondition(column="perimeter_area_ratio", op="quantile_ge", value=0.667)]),
            ],
        ),
        RegimeDimensionSpec(
            name="Geographic Biome (CONUS / Europe vs. Boreal)",
            min_bin_count=15,
            bins=[
                RegimeBinSpec(label="Temperate / Mediterranean", all_of=[RegimeCondition(column="is_boreal_biome", op="eq", value=0)]),
                RegimeBinSpec(label="Boreal / High-Latitude", all_of=[RegimeCondition(column="is_boreal_biome", op="eq", value=1)]),
            ],
        ),
    ]

    return FeatureSchema(
        name="hls_burn_scars",
        domain="multispectral_eo",
        id_col="id",
        split_col="split",
        features=features,
        regimes=regimes,
        dif_pdp_features=[
            "nbr_mean",
            "nbr_contrast_cnr",
            "patch_area_px",
            "dist_to_fire_edge_px",
            "ndvi_mean",
            "swir_ratio",
            "bg_nbr_std",
            "blue_haze_mean",
            "perimeter_area_ratio",
        ],
    )


HLS_BURN_SCARS_SCHEMA: FeatureSchema = build_hls_burn_scars_schema()


def register_multispectral_schemas() -> None:
    """Registers all built-in multispectral EO schemas in ``irtxai.study``."""
    for alias in ("hls_burn_scars", "multispectral_burn", "burn_scars"):
        register_schema(HLS_BURN_SCARS_SCHEMA, name=alias, overwrite=True)


register_multispectral_schemas()
"""Built-in time-domain astronomy ``FeatureSchema`` preset for ``irtxai``.

Provides ``ZTF_STAMPS_SCHEMA`` for 5-class Zwicky Transient Facility (ZTF) alert stamp
classification (``Asteroid``, ``SN``, ``AGN``, ``VS``, ``Bogus``) using ``63x63x3``
``(Science, Template, Difference)`` FITS triplets and alert photometry/catalog metadata.

Covers five physically grounded astrophysical covariate pillars:
  1. Photometric Signal & Detection SNR (``diff_peak_snr``, ``magpsf``, ``sigmapsf``, ``scorr``)
  2. Difference-Image Morphology & Asteroid Streak Geometry (``diff_elongation``, ``diff_concentration``, ``diff_fwhm_px``)
  3. Subtraction Artifacts, Dipoles & Cutout Masking (``diff_dipole_ratio``, ``diff_nan_frac``, ``sci_tmpl_corr``, ``isdiffpos``)
  4. Host-Galaxy / Progenitor Context (``tmpl_center_snr``, ``sgscore1``, ``distpsnr1``, ``distnr``)
  5. Sky Background, Galactic Plane Crowding & Bandpass (``abs_galactic_lat``, ``tmpl_crowding_frac``, ``fid``)

Pure Pydantic v2 definitions — zero Astropy/ALeRCE runtime dependency.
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


def build_ztf_stamps_schema() -> FeatureSchema:
    """Constructs the 5-pillar ZTF 5-Class Astronomical Stamp Explanatory IRT schema."""
    features = [
        # Pillar 1: Photometric Signal & Detection SNR
        FeatureSpec(name="diff_peak_snr", label=r"Diff.\ Peak SNR ($\mathrm{Peak}/\sigma_{\mathrm{MAD}}$)", group="photometry"),
        FeatureSpec(name="sci_peak_snr", label=r"Science Peak SNR", group="photometry"),
        FeatureSpec(name="diff_center_abs_flux", label="Diff. Core Flux ($|\\Delta F|$)", group="photometry", include_layer2=False),
        FeatureSpec(name="magpsf", label="PSF Apparent Magnitude ($m_{\\mathrm{PSF}}$)", group="photometry", units="mag"),
        FeatureSpec(name="sigmapsf", label="Magnitude Uncertainty ($\\sigma_m$)", group="photometry", units="mag"),
        FeatureSpec(name="scorr", label="ZTF Matched-Filter SNR (scorr)", group="photometry"),
        # Pillar 2: Morphology, PSF & Moving-Object Streak Geometry
        FeatureSpec(name="diff_elongation", label=r"Core Elongation ($\sqrt{\lambda_1/\lambda_2}$)", group="morphology"),
        FeatureSpec(name="diff_concentration", label="Flux Concentration ($3\\times 3 / 9\\times 9$)", group="morphology"),
        FeatureSpec(name="diff_fwhm_px", label="Measured Core FWHM (px)", group="morphology", units="px"),
        FeatureSpec(name="fwhm", label="Image Seeing FWHM (px)", group="morphology", units="px"),
        # Pillar 3: Subtraction Artifacts, Dipoles & Edge Masking
        FeatureSpec(name="diff_dipole_ratio", label=r"Dipole Ratio ($|\min|/\max$)", group="artifacts"),
        FeatureSpec(name="diff_nan_frac", label="Cutout Masked/NaN Fraction", group="artifacts"),
        FeatureSpec(name="sci_tmpl_corr", label="Science–Template Correlation ($r$)", group="artifacts"),
        FeatureSpec(name="isdiffpos", label="Positive Subtraction Flag", group="artifacts", is_binary=True),
        # Pillar 4: Host-Galaxy / Progenitor & Catalog Context
        FeatureSpec(name="tmpl_center_snr", label="Template Center SNR (Host/Star)", group="host_context"),
        FeatureSpec(name="sgscore1", label="PS1 Star/Galaxy Score (sgscore1)", group="host_context"),
        FeatureSpec(name="distpsnr1", label="Dist. to Nearest PS1 Source (arcsec)", group="host_context", units="arcsec"),
        FeatureSpec(name="distnr", label="Dist. to Nearest Ref. Source (px)", group="host_context", units="px"),
        # Pillar 5: Sky Background, Galactic Crowding & Filter
        FeatureSpec(name="abs_galactic_lat", label=r"Abs.\ Galactic Latitude ($|b|^\circ$)", group="sky_context", units="deg"),
        FeatureSpec(name="tmpl_crowding_frac", label="Field Stellar Crowding Frac.", group="sky_context"),
        FeatureSpec(name="tmpl_bg_mad", label="Template Sky Noise (MAD)", group="sky_context", include_layer2=False),
        FeatureSpec(name="is_r_band", label="ZTF r-Band Filter (vs. g/i)", group="sky_context", is_binary=True),
    ]

    regimes = [
        RegimeDimensionSpec(
            name="Astrophysical Source Class (5-Class)",
            min_bin_count=15,
            bins=[
                RegimeBinSpec(label="Asteroid (Solar System)", all_of=[RegimeCondition(column="class_name", op="eq", value="asteroid")]),
                RegimeBinSpec(label="Supernova (SN)", all_of=[RegimeCondition(column="class_name", op="eq", value="SN")]),
                RegimeBinSpec(label="Active Galactic Nucleus (AGN)", all_of=[RegimeCondition(column="class_name", op="eq", value="AGN")]),
                RegimeBinSpec(label="Variable Star (VS)", all_of=[RegimeCondition(column="class_name", op="eq", value="VS")]),
                RegimeBinSpec(label="Bogus / Artifact", all_of=[RegimeCondition(column="class_name", op="eq", value="bogus")]),
            ],
        ),
        RegimeDimensionSpec(
            name="Difference-Image Peak SNR",
            min_bin_count=15,
            bins=[
                RegimeBinSpec(label="Faint / Near-Noise (SNR < 8)", all_of=[RegimeCondition(column="diff_peak_snr", op="lt", value=8.0)]),
                RegimeBinSpec(label="Moderate SNR (8–25)", all_of=[RegimeCondition(column="diff_peak_snr", op="between", value=8.0, value_hi=25.0, inclusive_hi=True)]),
                RegimeBinSpec(label="High SNR (> 25)", all_of=[RegimeCondition(column="diff_peak_snr", op="gt", value=25.0)]),
            ],
        ),
        RegimeDimensionSpec(
            name="Apparent Magnitude (Brightness)",
            min_bin_count=15,
            bins=[
                RegimeBinSpec(label="Bright (< 18.0 mag)", all_of=[RegimeCondition(column="magpsf", op="lt", value=18.0)]),
                RegimeBinSpec(label="Intermediate (18.0–19.8 mag)", all_of=[RegimeCondition(column="magpsf", op="between", value=18.0, value_hi=19.8, inclusive_hi=True)]),
                RegimeBinSpec(label="Faint Limit (> 19.8 mag)", all_of=[RegimeCondition(column="magpsf", op="gt", value=19.8)]),
            ],
        ),
        RegimeDimensionSpec(
            name="Core Elongation (Point Source vs. Streak)",
            min_bin_count=15,
            bins=[
                RegimeBinSpec(label="Circular PSF (< 1.35)", all_of=[RegimeCondition(column="diff_elongation", op="lt", value=1.35)]),
                RegimeBinSpec(label="Mildly Elliptical (1.35–2.0)", all_of=[RegimeCondition(column="diff_elongation", op="between", value=1.35, value_hi=2.0, inclusive_hi=True)]),
                RegimeBinSpec(label="Elongated / Streak (> 2.0)", all_of=[RegimeCondition(column="diff_elongation", op="gt", value=2.0)]),
            ],
        ),
        RegimeDimensionSpec(
            name="Subtraction Dipole Artifact Ratio",
            min_bin_count=15,
            bins=[
                RegimeBinSpec(label="Clean Monopole (< 0.25)", all_of=[RegimeCondition(column="diff_dipole_ratio", op="lt", value=0.25)]),
                RegimeBinSpec(label="Mild Negative Ring (0.25–0.65)", all_of=[RegimeCondition(column="diff_dipole_ratio", op="between", value=0.25, value_hi=0.65, inclusive_hi=True)]),
                RegimeBinSpec(label="Strong Dipole (> 0.65)", all_of=[RegimeCondition(column="diff_dipole_ratio", op="gt", value=0.65)]),
            ],
        ),
        RegimeDimensionSpec(
            name="Template Host / Progenitor Brightness",
            min_bin_count=15,
            bins=[
                RegimeBinSpec(label="Orphan / Empty Sky (Tmpl SNR < 3)", all_of=[RegimeCondition(column="tmpl_center_snr", op="lt", value=3.0)]),
                RegimeBinSpec(label="Faint Host / Star (3–15)", all_of=[RegimeCondition(column="tmpl_center_snr", op="between", value=3.0, value_hi=15.0, inclusive_hi=True)]),
                RegimeBinSpec(label="Bright Core / Nuclear (> 15)", all_of=[RegimeCondition(column="tmpl_center_snr", op="gt", value=15.0)]),
            ],
        ),
        RegimeDimensionSpec(
            name="Galactic Plane Crowding (|b|)",
            min_bin_count=15,
            bins=[
                RegimeBinSpec(label="Galactic Plane (|b| < 15°)", all_of=[RegimeCondition(column="abs_galactic_lat", op="lt", value=15.0)]),
                RegimeBinSpec(label="Mid-Latitude (15°–40°)", all_of=[RegimeCondition(column="abs_galactic_lat", op="between", value=15.0, value_hi=40.0, inclusive_hi=True)]),
                RegimeBinSpec(label="Extragalactic Sky (|b| > 40°)", all_of=[RegimeCondition(column="abs_galactic_lat", op="gt", value=40.0)]),
            ],
        ),
        RegimeDimensionSpec(
            name="Cutout Edge / NaN Masking",
            min_bin_count=15,
            bins=[
                RegimeBinSpec(label="Clean Full Stamp (NaN = 0%)", all_of=[RegimeCondition(column="diff_nan_frac", op="le", value=1e-6)]),
                RegimeBinSpec(label="Masked / Edge Cutout (NaN > 0%)", all_of=[RegimeCondition(column="diff_nan_frac", op="gt", value=1e-6)]),
            ],
        ),
    ]

    return FeatureSchema(
        name="ztf_stamps",
        domain="astronomy_ztf",
        id_col="item_id",
        split_col="split",
        features=features,
        regimes=regimes,
        dif_pdp_features=[
            "diff_peak_snr",
            "magpsf",
            "diff_elongation",
            "diff_dipole_ratio",
            "tmpl_center_snr",
            "sgscore1",
            "abs_galactic_lat",
            "tmpl_crowding_frac",
            "diff_concentration",
        ],
    )


ZTF_STAMPS_SCHEMA: FeatureSchema = build_ztf_stamps_schema()


def register_astronomy_schemas() -> None:
    """Registers all built-in astronomy schemas in ``irtxai.study``."""
    for alias in ("ztf_stamps", "alerce_ztf", "astronomy"):
        register_schema(ZTF_STAMPS_SCHEMA, name=alias, overwrite=True)


register_astronomy_schemas()
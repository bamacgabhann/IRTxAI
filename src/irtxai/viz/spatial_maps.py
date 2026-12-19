"""Georeferenced Spatial 4PL Parameter & Pairwise DIF Maps for Segmentation IRT.

Maps superpixel-level Continuous IRT parameters (Consensus Difficulty ``b``, Ceiling ``d``,
Discrimination ``a``, Cross-Model Disagreement ``dif_b_std``, and Pairwise Architectural
DIF ``Delta_b(Model A) - Delta_b(Model B)``) directly back onto each tile's exact
``(H, W)`` raster grid via vectorized LUT lookup.

Produces two publication & GIS deliverables:
  1. **6-Panel Publication Tile Showcase** (:func:`plot_spatial_4pl_tile_showcase`):
     (a) True-Color RGB, (b) Burn False-Color (SWIR2-NIR-Red) + GT Perimeter,
     (c) Spatial Consensus Difficulty ``b_tilde``, (d) Spatial Confidence Ceiling ``d``,
     (e) Cross-Model Disagreement ``sigma(b_tilde)``, (f) Spatial Pairwise DIF Map.
  2. **QGIS-Ready 5-Band Float32 GeoTIFF** (:func:`export_spatial_4pl_geotiff`):
     Preserves the exact CRS and affine geotransform of each source ``*_merged.tif`` with
     labeled bands and ``NaN`` NoData outside evaluated burn superpixels.

Requires ``irtxai[geo]`` (``rasterio``) for reading source GeoTIFFs and exporting QGIS maps.
Compatible with Python >= 3.10.

Usage:
    uv run python -m irtxai.viz.spatial_maps \\
        --data-dir ./data/hls_burn_scars \\
        --study-dir ./OUTPUT/hls_burn_scars_geofm_zoo \\
        --model-a PrithviEO2_300M --model-b PrithviEO1_100M \\
        --n-auto 5 --export-geotiff
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

from irtxai.core.equating import EquatingResult, equate_item_banks
from irtxai.viz.style import save_figure, use_publication_style


# =============================================================================
# 1. RASTER LUT PAINTING & DISPLAY STRETCH HELPERS
# =============================================================================
def _percentile_rgb_stretch(
    img_hwc: np.ndarray,
    band_indices: tuple[int, int, int],
    valid_mask: np.ndarray | None = None,
    p_lo: float = 2.0,
    p_hi: float = 98.0,
    gamma: float = 0.85,
) -> np.ndarray:
    """Builds a crisp ``(H, W, 3)`` display RGB array in ``[0, 1]`` using percentile stretching."""
    out = np.zeros((img_hwc.shape[0], img_hwc.shape[1], 3), dtype=np.float32)
    vm = valid_mask if (valid_mask is not None and np.any(valid_mask)) else np.ones(img_hwc.shape[:2], dtype=bool)

    for ch_out, b_idx in enumerate(band_indices):
        band = img_hwc[:, :, b_idx].astype(np.float32)
        vals = band[vm]
        vals = vals[np.isfinite(vals)]
        if len(vals) == 0:
            continue
        lo = float(np.percentile(vals, p_lo))
        hi = float(np.percentile(vals, p_hi))
        if hi <= lo + 1e-6:
            hi = lo + 1e-3
        scaled = np.clip((band - lo) / (hi - lo), 0.0, 1.0)
        if gamma != 1.0:
            scaled = np.power(scaled, gamma)
        out[:, :, ch_out] = np.where(vm, scaled, 0.0)
    return out


def paint_superpixel_scalar_map(
    sp_map: np.ndarray,
    sp_labels: np.ndarray,
    values: np.ndarray,
    *,
    fill_value: float = np.nan,
) -> np.ndarray:
    """Vectorized ``O(H * W)`` LUT painting of superpixel scalars onto a 2D raster."""
    max_id = max(int(sp_map.max()), int(np.max(sp_labels)) if len(sp_labels) > 0 else 0)
    lut = np.full(max_id + 1, fill_value, dtype=np.float32)
    valid = (sp_labels > 0) & (sp_labels <= max_id) & np.isfinite(values)
    lut[sp_labels[valid].astype(np.int64)] = values[valid].astype(np.float32)
    return lut[sp_map]


def build_tile_4pl_rasters(
    tile_stem: str,
    sp_map: np.ndarray,
    df_tile_items: pd.DataFrame,
    *,
    pairwise_dif_col: str | None = None,
) -> dict[str, np.ndarray]:
    """Constructs 2D float32 rasters for 4PL consensus parameters and optional pairwise DIF."""
    sp_labels = df_tile_items["superpixel_label"].to_numpy(dtype=np.int64)
    rasters: dict[str, np.ndarray] = {}

    for key, col in (
        ("consensus_b", "consensus_b_equated"),
        ("consensus_d", "consensus_d"),
        ("consensus_a", "consensus_a_equated"),
        ("dif_b_std", "dif_b_std"),
    ):
        if col in df_tile_items.columns:
            rasters[key] = paint_superpixel_scalar_map(
                sp_map,
                sp_labels,
                df_tile_items[col].to_numpy(dtype=np.float64),
            )
        else:
            rasters[key] = np.full(sp_map.shape, np.nan, dtype=np.float32)

    if pairwise_dif_col is not None and pairwise_dif_col in df_tile_items.columns:
        rasters["pairwise_dif"] = paint_superpixel_scalar_map(
            sp_map,
            sp_labels,
            df_tile_items[pairwise_dif_col].to_numpy(dtype=np.float64),
        )
    else:
        rasters["pairwise_dif"] = np.full(sp_map.shape, np.nan, dtype=np.float32)

    return rasters


# =============================================================================
# 2. AUTOMATIC SHOWCASE TILE SELECTOR
# =============================================================================
def select_showcase_tiles(
    df_items_merged: pd.DataFrame,
    *,
    pairwise_dif_col: str | None = None,
    min_superpixels: int = 25,
    n_tiles: int = 5,
) -> list[tuple[str, str]]:
    """Selects diverse, scientifically illuminating tiles for Spatial 4PL visualization.

    Returns a deduplicated list of ``(tile_stem, selection_reason)`` tuples prioritizing:
      1. Peak Cross-Model Disagreement (``dif_b_std``)
      2. Smokiest / Haziest Burn Tile (``blue_haze_mean``)
      3. Most Fragmented / Dendritic Perimeter (``perimeter_area_ratio``)
      4. Lowest-Severity / Regrowth Burn (highest ``nbr_mean``)
      5. Largest Pairwise DIF Contrast (``|pairwise_dif_col|``)
    """
    agg_spec: dict[str, tuple[str, Any]] = {
        "n_sp": ("item_id", "size"),
        "mean_dif_std": ("dif_b_std", "mean"),
        "mean_b": ("consensus_b_equated", "mean"),
        "mean_d": ("consensus_d", "mean"),
    }
    for opt_col, alias in (
        ("blue_haze_mean", "mean_haze"),
        ("perimeter_area_ratio", "mean_par"),
        ("nbr_mean", "mean_nbr"),
    ):
        if opt_col in df_items_merged.columns:
            agg_spec[alias] = (opt_col, "mean")

    if pairwise_dif_col is not None and pairwise_dif_col in df_items_merged.columns:
        df_tmp = df_items_merged.copy()
        df_tmp["_abs_pdif"] = df_tmp[pairwise_dif_col].abs()
        agg_spec["mean_abs_pdif"] = ("_abs_pdif", "mean")
    else:
        df_tmp = df_items_merged

    tile_stats = df_tmp.groupby("tile_stem", as_index=False).agg(**agg_spec)
    tile_stats = tile_stats[tile_stats["n_sp"] >= min_superpixels].reset_index(drop=True)
    if tile_stats.empty:
        tile_stats = df_tmp.groupby("tile_stem", as_index=False).agg(**agg_spec)

    criteria: list[tuple[str, str, bool]] = [
        ("mean_dif_std", "Highest Cross-Model Disagreement", False),
        ("mean_haze", "Smokiest / Haziest Wildfire Tile", False),
        ("mean_par", "Most Dendritic / Complex Fire Perimeter", False),
        ("mean_nbr", "Lowest-Severity / Regrowth Scar", False),
        ("mean_abs_pdif", "Peak Pairwise Model DIF Contrast", False),
        ("mean_b", "Hardest Overall Burn Tile", False),
    ]

    picked: list[tuple[str, str]] = []
    used: set[str] = set()

    for col, reason, asc in criteria:
        if len(picked) >= n_tiles:
            break
        if col not in tile_stats.columns:
            continue
        sub = tile_stats[~tile_stats["tile_stem"].isin(used)].dropna(subset=[col])
        if sub.empty:
            continue
        best_stem = str(sub.sort_values(col, ascending=asc).iloc[0]["tile_stem"])
        picked.append((best_stem, reason))
        used.add(best_stem)

    return picked


# =============================================================================
# 3. 6-PANEL PUBLICATION FIGURE & QGIS GEOTIFF EXPORTER
# =============================================================================
def plot_spatial_4pl_tile_showcase(
    tile_stem: str,
    img_hwc: np.ndarray,
    gt_mask: np.ndarray,
    rasters: dict[str, np.ndarray],
    *,
    model_a: str | None = None,
    model_b: str | None = None,
    subtitle_note: str | None = None,
    tile_meta: dict[str, Any] | None = None,
    out_dir: str | Path | None = None,
    stem: str | None = None,
) -> Any:
    """Renders a 2x3 (6-panel) publication-grade Spatial 4PL Parameter & DIF showcase."""
    valid_px = gt_mask >= 0
    burn_bin = (gt_mask == 1).astype(np.float32)

    # Panel (a) & (b): True-Color RGB (Red=2, Green=1, Blue=0) & Burn False-Color (SWIR2=5, NIR=3, Red=2)
    rgb_vis = _percentile_rgb_stretch(img_hwc, (2, 1, 0), valid_mask=valid_px, gamma=0.82)
    fc_vis = _percentile_rgb_stretch(img_hwc, (5, 3, 2), valid_mask=valid_px, gamma=0.85)

    # Neutral grayscale NIR backdrop for Panels (c)-(f) so landscape context stays visible outside scars
    nir_gray = _percentile_rgb_stretch(img_hwc, (3, 3, 3), valid_mask=valid_px, gamma=0.90)[:, :, 0]
    nir_backdrop = 0.18 + 0.55 * nir_gray

    b_map = rasters["consensus_b"]
    d_map = rasters["consensus_d"]
    std_map = rasters["dif_b_std"]
    pdif_map = rasters["pairwise_dif"]

    with use_publication_style():
        fig, axes = plt.subplots(2, 3, figsize=(15.4, 9.6))
        ax_rgb, ax_fc, ax_b = axes[0]
        ax_d, ax_std, ax_dif = axes[1]

        # (a) True-Color RGB
        ax_rgb.imshow(rgb_vis)
        ax_rgb.contour(burn_bin, levels=[0.5], colors=["#00ffcc"], linewidths=0.75, alpha=0.85)
        ax_rgb.set_title("(a) True-Color RGB + GT Perimeter", fontweight="bold")

        # (b) SWIR2-NIR-Red Burn False-Color
        ax_fc.imshow(fc_vis)
        ax_fc.contour(burn_bin, levels=[0.5], colors=["#ffffff"], linewidths=0.80, alpha=0.90)
        ax_fc.set_title("(b) False-Color (SWIR2–NIR–Red)", fontweight="bold")

        # (c) Spatial Consensus Difficulty (b_tilde)
        ax_b.imshow(nir_backdrop, cmap="gray", vmin=0.0, vmax=1.0)
        b_valid = b_map[np.isfinite(b_map)]
        b_abs = float(max(0.8, np.percentile(np.abs(b_valid), 97))) if len(b_valid) else 1.5
        im_b = ax_b.imshow(b_map, cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-b_abs, vcenter=0.0, vmax=b_abs), alpha=0.92)
        ax_b.contour(burn_bin, levels=[0.5], colors=["#111111"], linewidths=0.45, alpha=0.6)
        cbar_b = fig.colorbar(im_b, ax=ax_b, fraction=0.046, pad=0.03)
        cbar_b.set_label(r"Equated Difficulty $\bar{\tilde{b}}_i$ (Blue=Easy, Red=Hard)", fontsize=8.0)
        ax_b.set_title(r"(c) Spatial Consensus Difficulty ($\bar{\tilde{b}}_i$)", fontweight="bold")

        # (d) Spatial Confidence Ceiling (d_i)
        ax_d.imshow(nir_backdrop, cmap="gray", vmin=0.0, vmax=1.0)
        im_d = ax_d.imshow(d_map, cmap="viridis", vmin=0.0, vmax=1.0, alpha=0.92)
        ax_d.contour(burn_bin, levels=[0.5], colors=["#111111"], linewidths=0.45, alpha=0.6)
        cbar_d = fig.colorbar(im_d, ax=ax_d, fraction=0.046, pad=0.03)
        cbar_d.set_label(r"Consensus Ceiling $d_i$ (Purple=Low, Yellow=1.0)", fontsize=8.0)
        ax_d.set_title(r"(d) Spatial Confidence Ceiling ($d_i$)", fontweight="bold")

        # (e) Spatial Cross-Model Disagreement sigma(b_tilde)
        ax_std.imshow(nir_backdrop, cmap="gray", vmin=0.0, vmax=1.0)
        s_valid = std_map[np.isfinite(std_map)]
        s_hi = float(max(0.4, np.percentile(s_valid, 98))) if len(s_valid) else 1.2
        im_std = ax_std.imshow(std_map, cmap="magma", vmin=0.0, vmax=s_hi, alpha=0.92)
        ax_std.contour(burn_bin, levels=[0.5], colors=["#ffffff"], linewidths=0.45, alpha=0.55)
        cbar_std = fig.colorbar(im_std, ax=ax_std, fraction=0.046, pad=0.03)
        cbar_std.set_label(r"Cross-Model DIF Std $\sigma(\tilde{b}_i)$", fontsize=8.0)
        ax_std.set_title(r"(e) Cross-Model Disagreement ($\sigma(\tilde{b}_i)$)", fontweight="bold")

        # (f) Spatial Pairwise DIF Map (Model A - Model B; negative = Model A stronger)
        ax_dif.imshow(nir_backdrop, cmap="gray", vmin=0.0, vmax=1.0)
        p_valid = pdif_map[np.isfinite(pdif_map)]
        if len(p_valid) > 0:
            p_abs = float(max(0.5, np.percentile(np.abs(p_valid), 97)))
            im_dif = ax_dif.imshow(
                pdif_map,
                cmap="RdBu_r",
                norm=TwoSlopeNorm(vmin=-p_abs, vcenter=0.0, vmax=p_abs),
                alpha=0.92,
            )
            ax_dif.contour(burn_bin, levels=[0.5], colors=["#111111"], linewidths=0.45, alpha=0.6)
            cbar_dif = fig.colorbar(im_dif, ax=ax_dif, fraction=0.046, pad=0.03)
            ma = model_a or "Model A"
            mb = model_b or "Model B"
            cbar_dif.set_label(f"Blue={ma} Easier | Red={mb} Easier", fontsize=7.8)
            ax_dif.set_title(f"(f) Spatial DIF: {ma} − {mb}", fontweight="bold")
        else:
            ax_dif.text(0.5, 0.5, "No Pairwise DIF Pair Selected", ha="center", va="center", transform=ax_dif.transAxes)
            ax_dif.set_title("(f) Spatial Pairwise DIF", fontweight="bold")

        for ax in axes.ravel():
            ax.set_xticks([])
            ax.set_yticks([])

        # Informative top banner with geographic & acquisition metadata
        meta_bits: list[str] = [tile_stem]
        if subtitle_note:
            meta_bits.append(subtitle_note)
        if tile_meta:
            lat = tile_meta.get("center_lat")
            lon = tile_meta.get("center_lon")
            yr = tile_meta.get("year")
            doy = tile_meta.get("doy")
            if lat is not None and lon is not None and np.isfinite(lat) and np.isfinite(lon):
                meta_bits.append(f"({float(lat):.2f}°N, {float(lon):.2f}°E)")
            if yr is not None and int(yr) > 0:
                meta_bits.append(f"Date={int(yr)}-DOY{int(doy):03d}")

        fig.suptitle("  |  ".join(meta_bits), fontweight="bold", fontsize=11.0, y=0.985)
        fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.958], w_pad=0.75, h_pad=0.95)

    if out_dir is not None:
        save_figure(fig, out_dir, stem or f"fig_spatial_4pl_{tile_stem}", close=False)
    return fig


def export_spatial_4pl_geotiff(
    source_image_tif: str | Path,
    rasters: dict[str, np.ndarray],
    out_tif: str | Path,
    *,
    pairwise_label: str = "pairwise_dif",
) -> Path:
    """Exports a georeferenced 5-band Float32 QGIS-ready GeoTIFF copying source CRS & transform.

    Bands written:
      1. ``consensus_b_equated``
      2. ``consensus_d_ceiling``
      3. ``consensus_a_equated``
      4. ``dif_b_std``
      5. ``<pairwise_label>``
    """
    try:
        import rasterio
    except ImportError as exc:
        raise ImportError(
            "GeoTIFF export requires 'rasterio'. Install with: `uv sync --extra geo`"
        ) from exc

    src_p = Path(source_image_tif)
    dst_p = Path(out_tif)
    dst_p.parent.mkdir(parents=True, exist_ok=True)

    band_keys = [
        ("consensus_b", "consensus_b_equated"),
        ("consensus_d", "consensus_d_ceiling"),
        ("consensus_a", "consensus_a_equated"),
        ("dif_b_std", "dif_b_std"),
        ("pairwise_dif", pairwise_label),
    ]

    with rasterio.open(src_p) as src:
        use_tiles = src.width >= 256 and src.height >= 256
        profile: dict[str, Any] = {
            "driver": "GTiff",
            "height": src.height,
            "width": src.width,
            "count": len(band_keys),
            "dtype": "float32",
            "crs": src.crs,
            "transform": src.transform,
            "nodata": float("nan"),
            "compress": "deflate",
            "tiled": use_tiles,
        }
        if use_tiles:
            profile["blockxsize"] = 256
            profile["blockysize"] = 256
        with rasterio.open(dst_p, "w", **profile) as dst:
            for b_idx, (r_key, desc) in enumerate(band_keys, start=1):
                arr = rasters.get(r_key)
                if arr is None:
                    arr = np.full((src.height, src.width), np.nan, dtype=np.float32)
                dst.write(arr.astype(np.float32), b_idx)
                dst.set_band_description(b_idx, desc)

    return dst_p


# =============================================================================
# 4. END-TO-END CLI RUNNER OVER CACHED `IRTStudy` HLS OUTPUTS
# =============================================================================
def _load_equated_study_tables(
    study_dir: Path,
    eval_split: str = "val",
) -> EquatingResult:
    """Loads cached per-model CIRT item banks from ``study_dir/cirt/`` and equates them."""
    cirt_dir = study_dir / "cirt"
    ev_csv = cirt_dir / "subject_evaluations.csv"
    if not ev_csv.is_file():
        raise FileNotFoundError(f"CIRT outputs not found at {cirt_dir}")

    df_ev = pd.read_csv(ev_csv)
    groups = list(dict.fromkeys(df_ev["group"].astype(str).tolist()))
    banks: dict[str, pd.DataFrame] = {}
    for grp in groups:
        p_file = cirt_dir / f"item_params_{grp.lower()}.parquet"
        if not p_file.is_file():
            cands = list(cirt_dir.glob(f"item_params_*{grp.lower()}*.parquet"))
            p_file = cands[0] if cands else p_file
        if p_file.is_file():
            banks[grp] = pd.read_parquet(p_file)

    if not banks:
        raise FileNotFoundError(f"No `item_params_*.parquet` files found inside {cirt_dir}")
    return equate_item_banks(banks, eval_split=eval_split, group_order=list(banks.keys()))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate 6-Panel Spatial 4PL Parameter/DIF Showcase Figures & QGIS GeoTIFFs."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("./data/hls_burn_scars"), help="HLS extracted data dir containing hls_tile_manifest.csv & superpixel_maps/.")
    parser.add_argument("--study-dir", type=Path, default=Path("./OUTPUT/hls_burn_scars_geofm_zoo"), help="IRTStudy output directory containing cirt/ item banks.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory (defaults to <study-dir>/spatial_4pl_maps).")
    parser.add_argument("--eval-split", type=str, default="val", help="Split to visualize (default: val).")
    parser.add_argument("--model-a", type=str, default="PrithviEO2_300M", help="First model for Panel (f) Pairwise DIF (Blue = Model A easier).")
    parser.add_argument("--model-b", type=str, default="PrithviEO1_100M", help="Second model for Panel (f) Pairwise DIF (Red = Model B easier).")
    parser.add_argument("--tiles", nargs="+", default=None, help="Optional explicit list of tile_stems to render.")
    parser.add_argument("--n-auto", type=int, default=5, help="Number of diverse showcase tiles to auto-select if --tiles is omitted.")
    parser.add_argument("--export-geotiff", action="store_true", help="Export 5-band QGIS-ready Float32 GeoTIFFs for rendered tiles.")
    parser.add_argument("--export-all-geotiffs", action="store_true", help="Export 5-band QGIS-ready GeoTIFFs for ALL tiles in eval-split.")
    args = parser.parse_args()

    from irtxai.domains.hls_extract import read_hls_tile_and_mask

    data_dir = args.data_dir.resolve()
    study_dir = args.study_dir.resolve()
    out_dir = (args.out_dir or (study_dir / "spatial_4pl_maps")).resolve()
    fig_dir = out_dir / "figures"
    tif_dir = out_dir / "geotiffs"
    fig_dir.mkdir(parents=True, exist_ok=True)

    df_tiles = pd.read_csv(data_dir / "hls_tile_manifest.csv")
    df_chars = pd.read_feather(data_dir / "hls_burn_scars_superpixel_chars.feather")
    df_chars = df_chars[df_chars["split"].astype(str).str.lower() == args.eval_split.lower()].copy()
    df_chars["item_id"] = df_chars["item_id"].astype(str)

    eq_res = _load_equated_study_tables(study_dir, eval_split=args.eval_split)
    df_cons = eq_res.consensus_items.copy()
    df_cons["item_id"] = df_cons["item_id"].astype(str)

    # Attach pairwise DIF column if both requested models exist in the study
    pdif_col: str | None = None
    ma_used, mb_used = args.model_a, args.model_b
    avail_models = eq_res.groups
    if ma_used not in avail_models or mb_used not in avail_models:
        if len(avail_models) >= 2:
            ma_used, mb_used = avail_models[0], avail_models[-1]
            print(f"[INFO] Pair ({args.model_a}, {args.model_b}) not both found; using ({ma_used}, {mb_used}).")
        else:
            ma_used, mb_used = None, None

    if ma_used is not None and mb_used is not None:
        pdif_col = f"dif_{ma_used}_minus_{mb_used}"
        pdif_series = eq_res.equated_dif[ma_used] - eq_res.equated_dif[mb_used]
        df_cons[pdif_col] = df_cons["item_id"].map(pdif_series.to_dict()).astype(np.float32)

    df_merged = pd.merge(df_chars, df_cons, on="item_id", how="inner")
    tile_lookup = df_tiles.set_index("tile_stem").to_dict(orient="index")

    if args.tiles:
        selected = [(t, "User-Selected Tile") for t in args.tiles]
    else:
        selected = select_showcase_tiles(
            df_merged,
            pairwise_dif_col=pdif_col,
            n_tiles=args.n_auto,
        )

    print(f"[Spatial 4PL Maps] Rendering {len(selected)} 6-panel showcase tiles (DIF: {ma_used} - {mb_used})...")
    for tile_stem, reason in selected:
        t_info = tile_lookup.get(tile_stem)
        if t_info is None:
            print(f"  [WARN] Tile '{tile_stem}' not found in hls_tile_manifest.csv; skipping.")
            continue
        df_t = df_merged[df_merged["tile_stem"] == tile_stem]
        if df_t.empty:
            continue

        img, mask, _ = read_hls_tile_and_mask(t_info["image_path"], t_info["mask_path"])
        npz = np.load(t_info["sp_npz_path"])
        sp_map = npz["sp_map"].astype(np.uint16)

        rasters = build_tile_4pl_rasters(tile_stem, sp_map, df_t, pairwise_dif_col=pdif_col)
        fig = plot_spatial_4pl_tile_showcase(
            tile_stem=tile_stem,
            img_hwc=img,
            gt_mask=mask,
            rasters=rasters,
            model_a=ma_used,
            model_b=mb_used,
            subtitle_note=reason,
            tile_meta=t_info,
            out_dir=fig_dir,
            stem=f"fig_spatial_4pl_{tile_stem}",
        )
        plt.close(fig)
        print(f"  [OK] {tile_stem} ({reason}) -> {fig_dir / f'fig_spatial_4pl_{tile_stem}.pdf'}")

        if args.export_geotiff and not args.export_all_geotiffs:
            tif_p = export_spatial_4pl_geotiff(
                t_info["image_path"],
                rasters,
                tif_dir / f"{tile_stem}_irt4pl.tif",
                pairwise_label=pdif_col or "pairwise_dif",
            )
            print(f"       QGIS GeoTIFF -> {tif_p}")

    if args.export_all_geotiffs:
        eval_stems = sorted(df_merged["tile_stem"].unique().tolist())
        print(f"[Spatial 4PL Maps] Exporting QGIS GeoTIFFs for all {len(eval_stems)} '{args.eval_split}' tiles...")
        for tile_stem in eval_stems:
            t_info = tile_lookup.get(tile_stem)
            if t_info is None:
                continue
            df_t = df_merged[df_merged["tile_stem"] == tile_stem]
            npz = np.load(t_info["sp_npz_path"])
            rasters = build_tile_4pl_rasters(tile_stem, npz["sp_map"].astype(np.uint16), df_t, pairwise_dif_col=pdif_col)
            export_spatial_4pl_geotiff(
                t_info["image_path"],
                rasters,
                tif_dir / f"{tile_stem}_irt4pl.tif",
                pairwise_label=pdif_col or "pairwise_dif",
            )
        print(f"  [OK] Exported {len(eval_stems)} QGIS 5-band GeoTIFFs -> {tif_dir}")

    print(f"\n=== Spatial 4PL Map Generation Complete -> {out_dir} ===")


if __name__ == "__main__":
    main()
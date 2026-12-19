"""HLS Burn Scars Mask-Constrained Superpixel IRT Item & 5-Pillar Extractor.

Prepares Harmonized Landsat Sentinel-2 (HLS) 6-band wildfire burn-scar datasets
(``ibm-nasa-geospatial/hls_burn_scars``, ``CEMS-HLS``, and boreal Alaska HLS tiles)
for ``irtxai`` v0.2.0 Continuous IRT and 3-Layer Explanatory IRT.

Key Design Decisions:
  1. **Mask-Constrained Spectral Superpixels (Zero Boundary Leakage):**
     Runs 6-band spectral SLIC strictly *inside* each contiguous GT burn-scar component
     (``mask == 1``), ignoring ``mask == -1`` NoData completely. Small burn patches
     (``area <= 1.5 * target_sp_area``) remain single intact items without artificial
     slicing, while larger scars partition into spectrally homogeneous sub-regions
     (separating charred interior cores from diffuse perimeter edges).
  2. **Reusable Compressed Superpixel Maps (`.npz`):**
     Saves compact ``uint16`` superpixel label maps and ``uint8`` valid unburned masks
     per tile so EVERY downstream model (classical spectral indices, U-Net, SegFormer,
     Prithvi-EO-1.0/2.0, TerraMind, DOFA, Clay, DINOv2) evaluates the exact same item
     bank in ~1 ms/chip via :func:`score_probability_map_on_superpixels`.
  3. **Scale-Matched Open-Set FP Energy for Logit-SDT Discount:**
     Divides summed unburned false-alarm probabilities (``mask == 0`` and ``p >= 0.10``)
     by the evaluation split's median superpixel area so ``E_FP`` and ``E_TP`` share the
     exact same superpixel-equivalent units.
  4. **100% Column Parity with ``HLS_BURN_SCARS_SCHEMA``:**
     Populates all 28 spectral, figure-ground contrast, geometry/perimeter, smoke/haze,
     and geographic biome (via exact GeoTIFF CRS -> WGS84 latitude) covariates directly.

Requires optional extra ``irtxai[geo]`` (``rasterio``, ``scikit-image``, ``scipy``).
Compatible with Python >= 3.10.

Usage:
    uv run python -m irtxai.domains.hls_extract \\
        --dataset-dir ./datasets/hls_burn_scars \\
        --out-dir ./data/hls_burn_scars \\
        --target-sp-area 256 \\
        --workers 8
"""

from __future__ import annotations

import argparse
import json
import re
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import ndimage
from tqdm import tqdm

try:
    import rasterio
    from rasterio.warp import transform_bounds
except ImportError as exc:
    raise ImportError(
        "HLS Burn Scars extraction requires 'rasterio'. Install with: `uv sync --extra geo`"
    ) from exc

try:
    from skimage.measure import label as cc_label
    from skimage.measure import regionprops
    from skimage.segmentation import slic
except ImportError as exc:
    raise ImportError(
        "HLS Burn Scars extraction requires 'scikit-image'. Install with: `uv sync --extra geo`"
    ) from exc

warnings.filterwarnings("ignore")

# Standard 6-band HLS Burn Scars channel order:
# 0: Blue (B02), 1: Green (B03), 2: Red (B04), 3: NIR (B8A), 4: SWIR1 (B11), 5: SWIR2 (B12)
HLS_BAND_NAMES: tuple[str, ...] = ("Blue", "Green", "Red", "NIR", "SWIR1", "SWIR2")
_MGRS_PATTERN = re.compile(r"HLS\.([A-Z0-9]+)\.(T\d{2}[A-Z]{3})\.(\d{4})(\d{3})", re.IGNORECASE)
_ISO_DATE_PATTERN = re.compile(r"(20\d{2})[-_]?(\d{2})[-_]?(\d{2})")

_SPLIT_DIR_ALIASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("train", ("training", "train")),
    ("val", ("validation", "val", "valid")),
    ("test", ("test", "testing")),
)
_MASK_DIR_NAMES: frozenset[str] = frozenset({"mask", "masks", "label", "labels", "gt", "ground_truth"})
_TIF_SUFFIXES: frozenset[str] = frozenset({".tif", ".tiff"})


# =============================================================================
# 1. ROBUST DATASET DISCOVERY & RASTER I/O
# =============================================================================
def parse_hls_filename_meta(fname: str) -> dict[str, Any]:
    """Parses sensor (S30/L30), MGRS tile, acquisition year, and DOY from HLS/CEMS filenames."""
    m = _MGRS_PATTERN.search(fname)
    if m:
        return {
            "sensor": m.group(1).upper(),
            "mgrs_tile": m.group(2).upper(),
            "year": int(m.group(3)),
            "doy": int(m.group(4)),
        }
    # Fallback ISO date parsing (e.g. CEMS-HLS filenames containing YYYY-MM-DD or YYYYMMDD)
    m_iso = _ISO_DATE_PATTERN.search(fname)
    if m_iso:
        try:
            ts = pd.Timestamp(year=int(m_iso.group(1)), month=int(m_iso.group(2)), day=int(m_iso.group(3)))
            up_name = fname.upper()
            if "S30" in up_name or "S2" in up_name:
                sensor_tag = "S30"
            elif "L30" in up_name or "L8" in up_name or "L9" in up_name:
                sensor_tag = "L30"
            else:
                sensor_tag = "HLS"
            return {"sensor": sensor_tag, "mgrs_tile": "unknown", "year": int(ts.year), "doy": int(ts.dayofyear)}
        except Exception:
            pass
    return {"sensor": "unknown", "mgrs_tile": "unknown", "year": -1, "doy": -1}


def _find_split_directories(dataset_dir: Path, max_depth: int = 2) -> tuple[Path, list[tuple[str, Path]]]:
    """Locates canonical ``(train, val, test)`` folders under ``dataset_dir`` (up to ``max_depth`` levels)."""
    def _match_in_root(root: Path) -> list[tuple[str, Path]]:
        if not root.is_dir():
            return []
        children_lower = {p.name.lower(): p for p in sorted(root.iterdir()) if p.is_dir() and not p.name.startswith(".")}
        found: list[tuple[str, Path]] = []
        for canon_split, aliases in _SPLIT_DIR_ALIASES:
            for alias in aliases:
                if alias in children_lower:
                    found.append((canon_split, children_lower[alias]))
                    break
        return found

    # Breadth-first search: check dataset_dir itself first, then nested repo subdirectories
    frontier: list[Path] = [dataset_dir]
    for _depth in range(max_depth + 1):
        next_frontier: list[Path] = []
        for cand_root in frontier:
            matches = _match_in_root(cand_root)
            if matches:
                return cand_root, matches
            if cand_root.is_dir():
                next_frontier.extend(
                    p for p in sorted(cand_root.iterdir()) if p.is_dir() and not p.name.startswith(".")
                )
        frontier = next_frontier

    return dataset_dir, []


def _is_mask_tif(path: Path, split_root: Path) -> bool:
    """Identifies whether a GeoTIFF is a burn-scar mask based on filename or subfolder name."""
    name_l = path.name.lower()
    stem_l = path.stem.lower()
    if (
        name_l.endswith(".mask.tif")
        or name_l.endswith(".mask.tiff")
        or stem_l.endswith("_mask")
        or stem_l.endswith("_masks")
        or stem_l.endswith("_label")
        or stem_l.endswith("_gt")
        or stem_l.startswith("mask_")
    ):
        return True
    try:
        rel_parts = [p.lower() for p in path.relative_to(split_root).parts[:-1]]
        if any(part in _MASK_DIR_NAMES for part in rel_parts):
            return True
    except ValueError:
        pass
    return False


def _canonical_pair_key(path: Path) -> str:
    """Strips common scene/mask suffixes so ``*_merged.tif``, ``*_satellite.tif``, and ``*.mask.tif`` pair 1-to-1."""
    stem = path.stem  # removes .tif / .tiff
    # Remove double-extension `.mask` (e.g. `foo.mask.tif` -> `foo`)
    if stem.lower().endswith(".mask"):
        stem = stem[:-5]
    for suffix in (
        "_merged",
        "_satellite",
        "_sat",
        "_scene",
        "_image",
        "_img",
        "_hls",
        "_mask",
        "_masks",
        "_label",
        "_gt",
    ):
        if stem.lower().endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    for prefix in ("mask_", "scene_", "satellite_"):
        if stem.lower().startswith(prefix):
            stem = stem[len(prefix) :]
            break
    return stem


def discover_hls_tile_pairs(dataset_dir: Path) -> pd.DataFrame:
    """Discovers ``(scene.tif, mask.tif)`` pairs across ``train/training``, ``val/validation``, and ``test/testing``.

    Automatically supports:
      - Nested repository root folders (e.g., ``<dataset_dir>/<repo_subdir>/train/...``)
      - Flexible split directory names (``train``/``training``, ``val``/``validation``/``valid``, ``test``/``testing``)
      - Flat split folders (``*_merged.tif`` + ``*.mask.tif``) AND nested ``scenes/`` + ``masks/`` subfolders
      - Both ``.tif`` and ``.tiff`` extensions, while skipping index files and flagging < 1 KB Git LFS stubs.
    """
    dataset_dir = Path(dataset_dir).resolve()
    resolved_root, split_dirs = _find_split_directories(dataset_dir, max_depth=2)
    if resolved_root != dataset_dir:
        print(f"[HLS Discovery] Auto-detected nested dataset root: {resolved_root}")

    rows: list[dict[str, Any]] = []
    for split_name, folder in split_dirs:
        all_tifs = sorted(
            p for p in folder.rglob("*")
            if p.is_file()
            and p.suffix.lower() in _TIF_SUFFIXES
            and not any(part.startswith(".") for part in p.relative_to(folder).parts)
        )
        if not all_tifs:
            continue

        scenes_by_key: dict[str, Path] = {}
        masks_by_key: dict[str, Path] = {}

        for tif_p in all_tifs:
            if tif_p.stat().st_size < 1024:
                raise RuntimeError(
                    f"Detected tiny ({tif_p.stat().st_size} B) GeoTIFF '{tif_p.name}' — "
                    "this looks like an unresolved Git LFS pointer. Re-download with "
                    "`huggingface_hub.snapshot_download` or `uv run hf download`."
                )
            name_l = tif_p.name.lower()
            if "index" in name_l:
                continue

            key = _canonical_pair_key(tif_p)
            if _is_mask_tif(tif_p, folder):
                masks_by_key.setdefault(key, tif_p)
            else:
                # Prefer explicit `*_merged.tif` if multiple scene variants share a key
                if key not in scenes_by_key or name_l.endswith("_merged.tif"):
                    scenes_by_key[key] = tif_p

        for key in sorted(scenes_by_key.keys()):
            mask_path = masks_by_key.get(key)
            if mask_path is None:
                continue
            img_path = scenes_by_key[key]
            meta = parse_hls_filename_meta(img_path.name)
            rows.append({
                "split": split_name,
                "tile_stem": key,
                "image_fname": img_path.name,
                "mask_fname": mask_path.name,
                "image_path": str(img_path),
                "mask_path": str(mask_path),
                **meta,
            })

    if not rows:
        subdirs = [p.name for p in sorted(dataset_dir.iterdir()) if p.is_dir()] if dataset_dir.is_dir() else []
        sample_files = [str(p.relative_to(dataset_dir)) for p in sorted(dataset_dir.rglob("*.tif*"))[:6]] if dataset_dir.is_dir() else []
        raise FileNotFoundError(
            f"No valid (scene.tif, mask.tif) tile pairs found under {dataset_dir}.\n"
            f"  Expected split subfolders: train/training, val/validation, and/or test/testing.\n"
            f"  Found top-level subdirs: {subdirs}\n"
            f"  Sample .tif* files:      {sample_files}"
        )
    return pd.DataFrame(rows)


def read_hls_tile_and_mask(
    image_path: str | Path,
    mask_path: str | Path,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Reads a 6-band (or 8-band CEMS-HLS) GeoTIFF and its mask, normalizing reflectance to ``[0, 1]``.

    Returns:
      - ``img``: ``(H, W, 6)`` float32 surface reflectance in ``[0, 1]`` (NaNs filled with 0.0).
      - ``mask``: ``(H, W)`` int16 array (``1`` = burn scar, ``0`` = unburned, ``-1`` = NoData).
      - ``geo_meta``: dict with ``center_lat``, ``center_lon``, ``raw_scale_factor``, ``nodata_frac``.
    """
    with rasterio.open(image_path) as src:
        arr_full = src.read().astype(np.float32)  # (C, H, W)
        if arr_full.shape[0] < 6:
            raise ValueError(f"Expected >= 6 HLS bands in {image_path}, got shape {arr_full.shape}")
        arr = arr_full[:6]
        nodata_val = src.nodata

        # Respect CEMS-HLS Band 7 (index 6) binary `dataMask` (0 = NoData, 1 = Valid) when present
        data_mask_invalid: np.ndarray | None = None
        if arr_full.shape[0] >= 7:
            b7 = arr_full[6]
            fin_b7 = b7[np.isfinite(b7)]
            if fin_b7.size > 0 and np.all((fin_b7 == 0.0) | (fin_b7 == 1.0)):
                data_mask_invalid = b7 == 0.0

        # Extract exact WGS84 geographic centroid for boreal-biome & spatial-split auditing
        center_lat, center_lon = np.nan, np.nan
        if src.crs is not None:
            try:
                west, south, east, north = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
                center_lat = 0.5 * (south + north)
                center_lon = 0.5 * (west + east)
            except Exception:
                pass

    with rasterio.open(mask_path) as msrc:
        mask_raw = msrc.read(1).astype(np.int16)

    # Identify invalid / NoData pixels across both image bands and mask (including uint8 255 fill)
    invalid = (mask_raw < 0) | (mask_raw > 1) | (~np.all(np.isfinite(arr), axis=0))
    if data_mask_invalid is not None:
        invalid |= data_mask_invalid
    if nodata_val is not None and np.isfinite(nodata_val):
        invalid |= np.any(arr == float(nodata_val), axis=0)
    # Catch standard HLS -9999 fill values even if header nodata tag is unset
    invalid |= np.any(arr <= -9000.0, axis=0)

    mask = mask_raw.copy()
    mask[invalid] = -1

    # Auto-detect reflectance scaling (0..1 float vs 0..10000 scaled integer HLS products)
    valid_px = ~invalid
    scale_factor = 1.0
    if np.any(valid_px):
        p98 = float(np.nanpercentile(arr[:, valid_px], 98))
        if p98 > 2.5:
            scale_factor = 10000.0
            arr = arr / scale_factor

    img = np.transpose(arr, (1, 2, 0))  # (H, W, 6)
    img = np.where(np.isfinite(img), np.clip(img, 0.0, 1.5), 0.0).astype(np.float32)

    geo_meta = {
        "center_lat": float(center_lat),
        "center_lon": float(center_lon),
        "raw_scale_factor": float(scale_factor),
        "nodata_frac": float(np.mean(invalid)),
    }
    return img, mask, geo_meta


# =============================================================================
# 2. MASK-CONSTRAINED SPECTRAL SUPERPIXEL GENERATION
# =============================================================================
def build_mask_constrained_superpixels(
    img_hwc: np.ndarray,
    mask_hw: np.ndarray,
    *,
    target_sp_area: int = 256,
    min_patch_area: int = 16,
    min_sp_area: int = 12,
    slic_compactness: float = 0.12,
) -> tuple[np.ndarray, np.ndarray, dict[int, dict[str, Any]]]:
    """Partitions GT burn-scar components (``mask == 1``) into Mask-Constrained Spectral Superpixels.

    Guarantees zero mixing of burned and unburned pixels inside any IRT item:
      - Small contiguous burn scars (``area <= 1.5 * target_sp_area``) stay intact as 1 item.
      - Larger burn scars are partitioned strictly within the component mask via 6-band SLIC
        on a tight component crop (10x-30x faster than full-tile SLIC).

    Returns:
      - ``sp_map``: ``(H, W)`` uint16 map where ``0`` = background/NoData and ``1..K`` = local superpixel IDs.
      - ``parent_map``: ``(H, W)`` uint16 map giving the parent connected-component ID for each burn pixel.
      - ``sp_meta``: dict mapping local ``sp_id -> {parent_patch_id, parent_area_px, parent_perimeter, parent_solidity}``.
    """
    h, w = mask_hw.shape
    burn_bin = (mask_hw == 1)
    sp_map = np.zeros((h, w), dtype=np.uint16)
    parent_map = np.zeros((h, w), dtype=np.uint16)
    sp_meta: dict[int, dict[str, Any]] = {}

    if not np.any(burn_bin):
        return sp_map, parent_map, sp_meta

    cc_img = cc_label(burn_bin, connectivity=2)
    props_list = regionprops(cc_img)
    next_sp_id = 1
    next_parent_id = 1

    for prop in props_list:
        comp_area = int(prop.area)
        if comp_area < min_patch_area:
            continue

        pid = next_parent_id
        next_parent_id += 1

        minr, minc, maxr, maxc = prop.bbox
        comp_crop_mask = (cc_img[minr:maxr, minc:maxc] == prop.label)
        parent_map[minr:maxr, minc:maxc][comp_crop_mask] = pid

        parent_perim = float(max(prop.perimeter, 1.0))
        parent_solidity = float(np.clip(prop.solidity, 0.0, 1.0))
        parent_info = {
            "parent_patch_id": pid,
            "parent_area_px": float(comp_area),
            "parent_perimeter_area_ratio": float(parent_perim / max(float(comp_area), 1.0)),
            "parent_solidity": parent_solidity,
        }

        # Keep compact burn patches intact as a single item
        if comp_area <= int(round(1.5 * target_sp_area)):
            sp_map[minr:maxr, minc:maxc][comp_crop_mask] = next_sp_id
            sp_meta[next_sp_id] = parent_info
            next_sp_id += 1
            continue

        # Partition larger scars strictly inside `comp_crop_mask` using 6-band spectral SLIC
        n_seg = max(2, int(round(comp_area / float(target_sp_area))))
        crop_img = img_hwc[minr:maxr, minc:maxc, :].astype(np.float64)

        # Standardize each band gently inside the component crop so spectral & spatial terms balance
        valid_vals = crop_img[comp_crop_mask]
        b_mean = np.mean(valid_vals, axis=0)
        b_std = np.std(valid_vals, axis=0) + 0.05
        crop_norm = np.clip((crop_img - b_mean) / b_std, -4.0, 4.0)

        try:
            seg_local = slic(
                crop_norm,
                n_segments=n_seg,
                compactness=slic_compactness,
                sigma=0.5,
                mask=comp_crop_mask,
                start_label=1,
                channel_axis=-1,
                enforce_connectivity=True,
            )
        except Exception:
            # Safe fallback: keep component intact if SLIC encounters a degenerate 1px-thin ribbon
            seg_local = comp_crop_mask.astype(np.int32)

        unique_labels, counts = np.unique(seg_local[comp_crop_mask], return_counts=True)
        valid_labels = [int(lbl) for lbl, cnt in zip(unique_labels, counts) if lbl > 0 and cnt >= min_sp_area]

        if not valid_labels:
            sp_map[minr:maxr, minc:maxc][comp_crop_mask] = next_sp_id
            sp_meta[next_sp_id] = parent_info
            next_sp_id += 1
            continue

        # Assign kept superpixels; absorb any tiny slivers (< min_sp_area) into nearest kept neighbor
        kept_mask = np.isin(seg_local, valid_labels) & comp_crop_mask
        sliver_mask = comp_crop_mask & (~kept_mask)
        if np.any(sliver_mask):
            _, nearest_idx = ndimage.distance_transform_edt(~kept_mask, return_indices=True)
            seg_local = seg_local.copy()
            seg_local[sliver_mask] = seg_local[nearest_idx[0][sliver_mask], nearest_idx[1][sliver_mask]]

        sub_sp_view = sp_map[minr:maxr, minc:maxc]
        for lbl in valid_labels:
            px_m = (seg_local == lbl) & comp_crop_mask
            if not np.any(px_m):
                continue
            sub_sp_view[px_m] = next_sp_id
            sp_meta[next_sp_id] = parent_info
            next_sp_id += 1

    return sp_map, parent_map, sp_meta


# =============================================================================
# 3. FIVE-PILLAR PHYSICAL FEATURE EXTRACTION (MATCHES `HLS_BURN_SCARS_SCHEMA` 1-TO-1)
# =============================================================================
def _process_single_hls_tile(task: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Processes one HLS tile: builds superpixels, saves `.npz` map, and extracts all 28 features."""
    row = task["tile_row"]
    sp_out_dir: Path = task["sp_out_dir"]
    target_sp_area: int = task["target_sp_area"]
    min_patch_area: int = task["min_patch_area"]
    min_sp_area: int = task["min_sp_area"]
    boreal_lat_thresh: float = task["boreal_lat_thresh"]

    img, mask, geo_meta = read_hls_tile_and_mask(row["image_path"], row["mask_path"])
    h, w, _ = img.shape

    valid_mask = mask >= 0
    burn_mask = mask == 1
    unburned_mask = mask == 0
    n_valid = int(np.sum(valid_mask))
    n_burn = int(np.sum(burn_mask))
    tile_burn_cov = float(n_burn / max(n_valid, 1))

    # Build Mask-Constrained Spectral Superpixels
    sp_map, parent_map, sp_meta = build_mask_constrained_superpixels(
        img,
        mask,
        target_sp_area=target_sp_area,
        min_patch_area=min_patch_area,
        min_sp_area=min_sp_area,
    )

    # Save reusable superpixel label map + valid unburned mask for all downstream models
    sp_npz_dir = sp_out_dir / str(row["split"])
    sp_npz_dir.mkdir(parents=True, exist_ok=True)
    sp_npz_path = sp_npz_dir / f"{row['tile_stem']}.npz"
    np.savez_compressed(
        sp_npz_path,
        sp_map=sp_map.astype(np.uint16),
        valid_unburned=unburned_mask.astype(np.uint8),
        gt_mask=mask.astype(np.int8),
    )

    n_sp_items = len(sp_meta)
    n_patches = len({m["parent_patch_id"] for m in sp_meta.values()}) if sp_meta else 0
    tile_summary = {
        "split": row["split"],
        "tile_stem": row["tile_stem"],
        "image_fname": row["image_fname"],
        "mask_fname": row["mask_fname"],
        "image_path": row["image_path"],
        "mask_path": row["mask_path"],
        "sp_npz_path": str(sp_npz_path),
        "sensor": row["sensor"],
        "mgrs_tile": row["mgrs_tile"],
        "year": int(row["year"]),
        "doy": int(row["doy"]),
        "center_lat": geo_meta["center_lat"],
        "center_lon": geo_meta["center_lon"],
        "raw_scale_factor": geo_meta["raw_scale_factor"],
        "nodata_frac": geo_meta["nodata_frac"],
        "tile_burn_coverage": tile_burn_cov,
        "n_burn_px": n_burn,
        "n_unburned_px": int(np.sum(unburned_mask)),
        "n_burn_patches": n_patches,
        "n_superpixels": n_sp_items,
    }

    if n_sp_items == 0:
        return tile_summary, []

    # Precompute 6-band spectral index maps once per tile
    blue = img[:, :, 0]
    green = img[:, :, 1]
    red = img[:, :, 2]
    nir = img[:, :, 3]
    swir1 = img[:, :, 4]
    swir2 = img[:, :, 5]

    nbr_map = (nir - swir2) / (nir + swir2 + 1e-6)
    ndvi_map = (nir - red) / (nir + red + 1e-6)
    ndwi_map = (green - nir) / (green + nir + 1e-6)
    mirbi_map = 10.0 * swir2 - 9.8 * swir1 + 2.0
    swir_ratio_map = (swir2 + 1e-4) / (swir1 + 1e-4)
    vis_albedo_map = (blue + green + red) / 3.0
    dark_shadow_map = ((nir < 0.08) & (vis_albedo_map < 0.08)).astype(np.float32)

    # Exact Euclidean distance from every burn pixel to nearest non-burn pixel (fire perimeter)
    dist_to_edge_fire = ndimage.distance_transform_edt(burn_mask).astype(np.float32)
    # Exact Euclidean distance to nearest chip border
    yy, xx = np.indices((h, w), dtype=np.float32)
    dist_to_border = np.minimum(np.minimum(yy, (h - 1) - yy), np.minimum(xx, (w - 1) - xx))

    # Precompute tile-level unburned fallback statistics (used only if a megafire fills the local ring)
    has_unburned = bool(np.any(unburned_mask))
    if has_unburned:
        tile_bg_nbr_mean = float(np.mean(nbr_map[unburned_mask]))
        tile_bg_nbr_std = float(np.std(nbr_map[unburned_mask]))
        tile_bg_nbr_p10 = float(np.percentile(nbr_map[unburned_mask], 10))
        tile_bg_swir2_mean = float(np.mean(swir2[unburned_mask]))
        tile_bg_swir2_std = float(np.std(swir2[unburned_mask]))
        tile_bg_vec6 = np.mean(img[unburned_mask], axis=0).astype(np.float64)
        tile_bg_dark = float(np.mean(dark_shadow_map[unburned_mask]))
    else:
        tile_bg_nbr_mean = 0.0
        tile_bg_nbr_std = 0.1
        tile_bg_nbr_p10 = 0.0
        tile_bg_swir2_mean = 0.15
        tile_bg_swir2_std = 0.05
        tile_bg_vec6 = np.zeros(6, dtype=np.float64)
        tile_bg_dark = 0.0

    is_boreal = (
        1.0
        if (np.isfinite(geo_meta["center_lat"]) and geo_meta["center_lat"] >= boreal_lat_thresh)
        else 0.0
    )

    # Precompute bounding boxes of all superpixels in a single pass
    sp_props = regionprops(sp_map)
    item_rows: list[dict[str, Any]] = []

    for sp_prop in sp_props:
        sp_id = int(sp_prop.label)
        p_info = sp_meta.get(sp_id)
        if p_info is None:
            continue

        minr, minc, maxr, maxc = sp_prop.bbox
        sp_area = float(sp_prop.area)
        ring_r = int(np.clip(round(0.35 * np.sqrt(sp_area)), 5, 25))

        ry0 = max(0, minr - ring_r)
        rx0 = max(0, minc - ring_r)
        ry1 = min(h, maxr + ring_r)
        rx1 = min(w, maxc + ring_r)

        sp_roi = (sp_map[ry0:ry1, rx0:rx1] == sp_id)
        unb_roi = unburned_mask[ry0:ry1, rx0:rx1]

        # Scale-adaptive annular unburned background ring around the superpixel
        struct_size = 2 * ring_r + 1
        y_k, x_k = np.ogrid[-ring_r : ring_r + 1, -ring_r : ring_r + 1]
        disk_k = (x_k * x_k + y_k * y_k) <= (ring_r * ring_r)
        dil_roi = ndimage.binary_dilation(sp_roi, structure=disk_k)
        bg_ring = dil_roi & unb_roi

        # Slice precomputed maps strictly to local ROI
        nbr_roi = nbr_map[ry0:ry1, rx0:rx1]
        ndvi_roi = ndvi_map[ry0:ry1, rx0:rx1]
        ndwi_roi = ndwi_map[ry0:ry1, rx0:rx1]
        mirbi_roi = mirbi_map[ry0:ry1, rx0:rx1]
        swir2_roi = swir2[ry0:ry1, rx0:rx1]
        swir_r_roi = swir_ratio_map[ry0:ry1, rx0:rx1]
        nir_roi = nir[ry0:ry1, rx0:rx1]
        blue_roi = blue[ry0:ry1, rx0:rx1]
        albedo_roi = vis_albedo_map[ry0:ry1, rx0:rx1]
        img_roi = img[ry0:ry1, rx0:rx1, :]
        dfire_roi = dist_to_edge_fire[ry0:ry1, rx0:rx1]
        dbord_roi = dist_to_border[ry0:ry1, rx0:rx1]
        dark_roi = dark_shadow_map[ry0:ry1, rx0:rx1]

        # Pillar 1: Burn Severity & Spectral Indices inside superpixel
        tgt_nbr = nbr_roi[sp_roi]
        nbr_mean = float(np.mean(tgt_nbr))
        nbr_p10 = float(np.percentile(tgt_nbr, 10))
        tgt_nbr_std = float(np.std(tgt_nbr))
        ndvi_mean = float(np.mean(ndvi_roi[sp_roi]))
        mirbi_mean = float(np.mean(mirbi_roi[sp_roi]))
        ndwi_mean = float(np.mean(ndwi_roi[sp_roi]))
        swir2_mean = float(np.mean(swir2_roi[sp_roi]))
        swir_ratio = float(np.mean(swir_r_roi[sp_roi]))
        nir_mean = float(np.mean(nir_roi[sp_roi]))
        tgt_vec6 = np.mean(img_roi[sp_roi], axis=0).astype(np.float64)

        # Pillar 2: Local Figure-Ground Spectral Contrast vs. Unburned Annular Ring
        if int(np.sum(bg_ring)) >= 12:
            bg_nbr_vals = nbr_roi[bg_ring]
            bg_nbr_mean = float(np.mean(bg_nbr_vals))
            bg_nbr_std = float(np.std(bg_nbr_vals))
            bg_dark_p10 = float(np.percentile(bg_nbr_vals, 10))
            bg_swir2_vals = swir2_roi[bg_ring]
            bg_swir2_mean = float(np.mean(bg_swir2_vals))
            bg_swir2_std = float(np.std(bg_swir2_vals))
            bg_vec6 = np.mean(img_roi[bg_ring], axis=0).astype(np.float64)
            dark_shadow_frac = float(np.mean(dark_roi[bg_ring]))
        else:
            # Deep megafire core fallback -> compare against tile's valid unburned surround
            bg_nbr_mean = tile_bg_nbr_mean
            bg_nbr_std = tile_bg_nbr_std
            bg_dark_p10 = tile_bg_nbr_p10
            bg_swir2_mean = tile_bg_swir2_mean
            bg_swir2_std = tile_bg_swir2_std
            bg_vec6 = tile_bg_vec6
            dark_shadow_frac = tile_bg_dark

        # Signed CNR: positive when burn scar has lower NBR / higher SWIR2 than surrounding unburned land
        nbr_contrast_cnr = float((bg_nbr_mean - nbr_mean) / (bg_nbr_std + 0.02))
        swir2_contrast_cnr = float((swir2_mean - bg_swir2_mean) / (bg_swir2_std + 0.01))
        spectral_l2_contrast = float(np.linalg.norm(tgt_vec6 - bg_vec6))

        # Pillar 3: Geometry, Perimeter Complexity & Core-vs.-Edge Status
        dist_fire_vals = dfire_roi[sp_roi]
        dist_to_fire_edge = float(np.mean(dist_fire_vals))
        # Boundary item if superpixel directly touches the fire perimeter (min dist <= 1.5 px)
        is_perimeter_edge = 1.0 if float(np.min(dist_fire_vals)) <= 1.5 else 0.0
        dist_to_tile_edge = float(np.min(dbord_roi[sp_roi]))
        # Local 3x3 dilated burn purity (gives smooth continuous edge-purity signal alongside binary flag)
        burn_roi = burn_mask[ry0:ry1, rx0:rx1]
        dil1 = ndimage.binary_dilation(sp_roi, iterations=1)
        burn_fraction = float(np.mean(burn_roi[dil1]))

        # Pillar 4: Atmospheric Smoke/Haze & Visible Illumination
        blue_haze_mean = float(np.mean(blue_roi[sp_roi]))
        visible_albedo_mean = float(np.mean(albedo_roi[sp_roi]))

        item_id = f"HLS_{row['tile_stem']}_sp{sp_id:04d}"
        cy_px, cx_px = sp_prop.centroid
        item_rows.append({
            # Identifiers & spatial metadata
            "id": item_id,
            "item_id": item_id,
            "split": str(row["split"]),
            "tile_stem": str(row["tile_stem"]),
            "image_fname": str(row["image_fname"]),
            "mask_fname": str(row["mask_fname"]),
            "mgrs_tile": str(row["mgrs_tile"]),
            "sensor": str(row["sensor"]),
            "year": int(row["year"]),
            "doy": int(row["doy"]),
            "center_lat": float(geo_meta["center_lat"]),
            "center_lon": float(geo_meta["center_lon"]),
            "parent_patch_id": int(p_info["parent_patch_id"]),
            "superpixel_label": int(sp_id),
            "centroid_y_px": float(cy_px),
            "centroid_x_px": float(cx_px),
            # Pillar 1: Burn Severity & Multispectral Indices
            "nbr_mean": nbr_mean,
            "nbr_p10": nbr_p10,
            "ndvi_mean": ndvi_mean,
            "mirbi_mean": mirbi_mean,
            "ndwi_mean": ndwi_mean,
            "swir2_mean": swir2_mean,
            "swir_ratio": swir_ratio,
            "nir_mean": nir_mean,
            # Pillar 2: Local Spectral Contrast & Dark-Target Confusers
            "nbr_contrast_cnr": nbr_contrast_cnr,
            "swir2_contrast_cnr": swir2_contrast_cnr,
            "spectral_l2_contrast": spectral_l2_contrast,
            "bg_nbr_std": bg_nbr_std,
            "bg_dark_confuser_p10": bg_dark_p10,
            "tgt_nbr_std": tgt_nbr_std,
            # Pillar 3: Burn-Patch Geometry, Perimeter Complexity & Edge Structure
            "patch_area_px": float(p_info["parent_area_px"]),
            "superpixel_area_px": sp_area,
            "perimeter_area_ratio": float(p_info["parent_perimeter_area_ratio"]),
            "patch_solidity": float(p_info["parent_solidity"]),
            "burn_fraction": burn_fraction,
            "is_perimeter_edge": is_perimeter_edge,
            "dist_to_fire_edge_px": dist_to_fire_edge,
            "dist_to_tile_edge_px": dist_to_tile_edge,
            # Pillar 4: Atmospheric Smoke/Haze & Illumination Proxies
            "blue_haze_mean": blue_haze_mean,
            "visible_albedo_mean": visible_albedo_mean,
            "dark_shadow_frac": dark_shadow_frac,
            # Pillar 5: Landscape & Regional Context
            "tile_burn_coverage": tile_burn_cov,
            "tile_burn_patch_count": float(n_patches),
            "is_boreal_biome": is_boreal,
        })

    return tile_summary, item_rows


# =============================================================================
# 4. ULTRA-FAST REUSABLE MODEL SCORER (FOR ANY GEOFM / U-NET / SPECTRAL MODEL)
# =============================================================================
def score_probability_map_on_superpixels(
    prob_map: np.ndarray,
    sp_map: np.ndarray,
    valid_unburned: np.ndarray,
    gt_mask: np.ndarray,
    *,
    median_sp_area: float = 256.0,
    fp_min_conf: float = 0.10,
    bin_thresh: float = 0.50,
) -> tuple[np.ndarray, float, tuple[int, int, int, int]]:
    """Scores any ``(H, W)`` burn probability map against a tile's precomputed superpixel map.

    Vectorized with ``np.bincount`` (~0.5-1.0 ms per tile), guaranteeing 100% consistent
    superpixel item responses, scale-matched open-set FP energy, and exact pixel confusion
    counts across every architecture (spectral baselines, CNNs, ViTs, and GeoFMs).

    Returns:
      - ``sp_probs``: 1D float32 array of length ``K`` (mean predicted burn probability for
        local superpixels ``1..K`` in ascending label order).
      - ``fp_energy``: float open-set false-positive energy on valid unburned pixels
        (``mask == 0`` & ``p >= fp_min_conf``), divided by ``median_sp_area`` so ``E_FP``
        and ``E_TP`` share identical superpixel-equivalent units.
      - ``(tp_px, fp_px, fn_px, tn_px)``: exact pixel confusion counts at ``bin_thresh``
        strictly over valid pixels (``gt_mask >= 0``).
    """
    prob = np.clip(np.asarray(prob_map, dtype=np.float32), 0.0, 1.0)
    max_sp = int(sp_map.max())
    if max_sp > 0:
        flat_sp = sp_map.ravel()
        flat_p = prob.ravel()
        counts = np.bincount(flat_sp, minlength=max_sp + 1)[1:]
        sums = np.bincount(flat_sp, weights=flat_p, minlength=max_sp + 1)[1:]
        sp_probs = np.where(counts > 0, sums / np.maximum(counts, 1), 0.0).astype(np.float32)
    else:
        sp_probs = np.zeros(0, dtype=np.float32)

    # Scale-matched open-set FP energy on valid unburned pixels
    unb_bool = valid_unburned.astype(bool)
    if np.any(unb_bool):
        p_unb = prob[unb_bool]
        fp_px_energy = float(np.sum(p_unb[p_unb >= fp_min_conf], dtype=np.float64))
        fp_energy = fp_px_energy / max(float(median_sp_area), 1.0)
    else:
        fp_energy = 0.0

    # Exact pixel-level binary confusion matrix strictly on valid pixels (gt_mask >= 0)
    valid = gt_mask >= 0
    pred_pos = (prob >= bin_thresh) & valid
    gt_pos = (gt_mask == 1) & valid
    tp_px = int(np.sum(pred_pos & gt_pos))
    fp_px = int(np.sum(pred_pos & (~gt_pos)))
    fn_px = int(np.sum((~pred_pos) & gt_pos))
    tn_px = int(np.sum((~pred_pos) & (~gt_pos) & valid))

    return sp_probs, fp_energy, (tp_px, fp_px, fn_px, tn_px)


# =============================================================================
# 5. MAIN EXTRACTION ORCHESTRATOR & DATASET AUDIT
# =============================================================================
def extract_hls_burn_scars_superpixels(
    dataset_dir: Path,
    out_dir: Path,
    *,
    target_sp_area: int = 256,
    min_patch_area: int = 16,
    min_sp_area: int = 12,
    boreal_lat_thresh: float = 50.0,
    workers: int = 8,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Audits ``dataset_dir``, builds Mask-Constrained Superpixels, and saves Feather + `.npz` bank."""
    dataset_dir = Path(dataset_dir).resolve()
    out_dir = Path(out_dir).resolve()
    sp_out_dir = out_dir / "superpixel_maps"
    out_dir.mkdir(parents=True, exist_ok=True)
    sp_out_dir.mkdir(parents=True, exist_ok=True)

    df_tiles_raw = discover_hls_tile_pairs(dataset_dir)
    print(
        f"[HLS Burn Scars] Discovered {len(df_tiles_raw):,} tile pairs across splits: "
        f"{df_tiles_raw['split'].value_counts().to_dict()}"
    )

    # Audit MGRS spatial overlap between training and validation (important EO leakage check!)
    tr_mgrs = set(df_tiles_raw.loc[df_tiles_raw["split"] == "train", "mgrs_tile"])
    va_mgrs = set(df_tiles_raw.loc[df_tiles_raw["split"] == "val", "mgrs_tile"])
    overlap_mgrs = sorted((tr_mgrs & va_mgrs) - {"unknown"})
    print(
        f"[HLS Spatial Audit] Unique MGRS tiles: train={len(tr_mgrs)}, val={len(va_mgrs)}, "
        f"shared MGRS tiles={len(overlap_mgrs)}"
    )

    tasks = [
        {
            "tile_row": r.to_dict(),
            "sp_out_dir": sp_out_dir,
            "target_sp_area": target_sp_area,
            "min_patch_area": min_patch_area,
            "min_sp_area": min_sp_area,
            "boreal_lat_thresh": boreal_lat_thresh,
        }
        for _, r in df_tiles_raw.iterrows()
    ]

    tile_summaries: list[dict[str, Any]] = []
    all_item_rows: list[dict[str, Any]] = []

    if workers <= 1:
        for tsk in tqdm(tasks, desc="Extracting HLS Mask-Constrained Superpixels"):
            t_sum, i_rows = _process_single_hls_tile(tsk)
            tile_summaries.append(t_sum)
            all_item_rows.extend(i_rows)
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for t_sum, i_rows in tqdm(
                ex.map(_process_single_hls_tile, tasks),
                total=len(tasks),
                desc="Extracting HLS Mask-Constrained Superpixels",
            ):
                tile_summaries.append(t_sum)
                all_item_rows.extend(i_rows)

    df_tiles = pd.DataFrame(tile_summaries)
    df_items = pd.DataFrame(all_item_rows)

    # Save manifests & characteristics
    tiles_csv = out_dir / "hls_tile_manifest.csv"
    chars_feather = out_dir / "hls_burn_scars_superpixel_chars.feather"
    df_tiles.to_csv(tiles_csv, index=False)
    df_items.to_feather(chars_feather)

    # Record median superpixel area per split so FP energy scaling stays 100% deterministic
    val_items = df_items[df_items["split"] == "val"]
    med_sp_area_val = float(val_items["superpixel_area_px"].median()) if not val_items.empty else float(target_sp_area)
    med_sp_area_all = float(df_items["superpixel_area_px"].median()) if not df_items.empty else float(target_sp_area)
    meta_summary = {
        "dataset_dir": str(dataset_dir),
        "target_sp_area": target_sp_area,
        "min_patch_area": min_patch_area,
        "min_sp_area": min_sp_area,
        "n_tiles_total": int(len(df_tiles)),
        "n_tiles_by_split": df_tiles["split"].value_counts().to_dict(),
        "n_items_total": int(len(df_items)),
        "n_items_by_split": df_items["split"].value_counts().to_dict(),
        "median_sp_area_val_px": med_sp_area_val,
        "median_sp_area_all_px": med_sp_area_all,
        "shared_mgrs_tiles_train_val": overlap_mgrs,
    }
    (out_dir / "hls_extraction_meta.json").write_text(json.dumps(meta_summary, indent=2), encoding="utf-8")

    # Print concise dataset & 5-pillar summary report
    print("\n=== HLS Burn Scars Dataset & Mask-Constrained Superpixel Summary ===")
    for sp_name, g_t in df_tiles.groupby("split", sort=False):
        g_i = df_items[df_items["split"] == sp_name]
        n_pos_tiles = int((g_t["n_superpixels"] > 0).sum())
        n_neg_tiles = int((g_t["n_superpixels"] == 0).sum())
        burn_pct = 100.0 * float(g_t["n_burn_px"].sum()) / max(float((g_t["n_burn_px"] + g_t["n_unburned_px"]).sum()), 1.0)
        print(
            f"  Split '{sp_name:5s}': {len(g_t):4d} tiles ({n_pos_tiles} burn + {n_neg_tiles} empty-burn) | "
            f"Burn pixel share={burn_pct:.2f}% | "
            f"Superpixel IRT items={len(g_i):,} (median area={g_i['superpixel_area_px'].median():.0f} px, "
            f"perimeter edge={100.0 * g_i['is_perimeter_edge'].mean():.1f}%)"
        )

    if not val_items.empty:
        diag_cols = [
            "nbr_mean",
            "ndvi_mean",
            "mirbi_mean",
            "ndwi_mean",
            "swir2_mean",
            "nbr_contrast_cnr",
            "swir2_contrast_cnr",
            "spectral_l2_contrast",
            "patch_area_px",
            "superpixel_area_px",
            "is_perimeter_edge",
            "dist_to_fire_edge_px",
            "blue_haze_mean",
            "tile_burn_coverage",
            "is_boreal_biome",
        ]
        diag_rows = []
        for col in diag_cols:
            s = val_items[col].astype(float).dropna()
            diag_rows.append({
                "Feature": col,
                "P10": round(float(s.quantile(0.10)), 3) if len(s) else np.nan,
                "Median": round(float(s.median()), 3) if len(s) else np.nan,
                "P90": round(float(s.quantile(0.90)), 3) if len(s) else np.nan,
            })
        print(f"\n--- Validation Split 5-Pillar Feature Distribution (n={len(val_items):,} superpixel items) ---")
        print(pd.DataFrame(diag_rows).to_markdown(index=False))

    print(
        f"\n[Extraction Complete]\n"
        f"  - Tile Manifest:         {tiles_csv}\n"
        f"  - Superpixel Chars:      {chars_feather}\n"
        f"  - Superpixel Maps Dir:   {sp_out_dir}"
    )
    return df_tiles, df_items


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract Mask-Constrained Spectral Superpixels & 5-Pillar Characteristics for HLS Burn Scars."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("./datasets/hls_burn_scars"),
        help="Path to downloaded hls_burn_scars directory containing training/ and validation/.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("./data/hls_burn_scars"),
        help="Output directory for tile manifest, superpixel maps (.npz), and characteristics feather.",
    )
    parser.add_argument(
        "--target-sp-area",
        type=int,
        default=256,
        help="Target area (pixels) per Mask-Constrained Superpixel (~23 ha at 30m HLS; default 256).",
    )
    parser.add_argument("--min-patch-area", type=int, default=16, help="Minimum connected burn patch area in pixels (default 16).")
    parser.add_argument("--min-sp-area", type=int, default=12, help="Minimum superpixel area in pixels before neighbor merge (default 12).")
    parser.add_argument("--boreal-lat", type=float, default=50.0, help="Latitude threshold (>= deg N) flagging boreal biome (default 50.0).")
    parser.add_argument("--workers", type=int, default=8, help="Thread worker count (default 8).")
    args = parser.parse_args()

    extract_hls_burn_scars_superpixels(
        dataset_dir=args.dataset_dir,
        out_dir=args.out_dir,
        target_sp_area=args.target_sp_area,
        min_patch_area=args.min_patch_area,
        min_sp_area=args.min_sp_area,
        boreal_lat_thresh=args.boreal_lat,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
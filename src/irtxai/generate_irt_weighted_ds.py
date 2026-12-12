import os
import re
import yaml
import warnings
from glob import glob
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from irtxai.globals import ARCHITECTURES, DATASETS
from irtxai.utils import load_with_id

load_dotenv()
warnings.filterwarnings("ignore")

OUTPUT_DIR: Path = Path.cwd() / os.getenv("OUTPUT_DIR", "OUTPUT")
DATA_DIR: Path = Path.cwd() / os.getenv("DATA_DIR", "data")

FAMILY_ORDER_CANONICAL = ["YOLOv8", "YOLOv9", "YOLO11", "YOLO12", "YOLOv10", "YOLO26"]
FAMILY_CANON_LOOKUP: dict[str, str] = {f.upper(): f for f in FAMILY_ORDER_CANONICAL}

# Build case-insensitive lookup maps from globals.ARCHITECTURES
ARCH_META_LOWER: dict[str, tuple[str, dict]] = {
    name.lower(): (name, meta) for name, meta in ARCHITECTURES.items()
}


def get_arch_info(arch_tag: str) -> tuple[str, dict]:
    """
    Resolves any architecture tag (e.g. 'yolov8n', 'YOLOV10X', 'YOLO11m') to its canonical
    display name and metadata dictionary from `odetect_irt.globals.ARCHITECTURES`.
    """
    key = arch_tag.strip().lower()
    if key in ARCH_META_LOWER:
        return ARCH_META_LOWER[key]

    # Graceful fallback if an unlisted architecture is ever encountered
    m = re.match(r"^(yolov?\d+)([a-z])$", key)
    fam_raw = m.group(1).upper() if m else key.upper()
    fam = FAMILY_CANON_LOOKUP.get(fam_raw, fam_raw)
    return arch_tag, {
        "family": fam,
        "size": "",
        "size_category": "",
        "letter": m.group(2) if m else "",
        "family_sort": 99,
        "size_sort": 99,
        "layers": 0,
        "parameters": 0,
        "GFLOPs": 0.0,
    }


def build_irt_weighted_dataset_yaml(
    base_dataset: str = 'SSDD',
    base_yaml_path: str | Path | None = None,
    output_dataset_name: str = 'SSDD_IRT',
    weights_df: pd.DataFrame | None = None,
    weights_csv_path: str | Path | None = None
):
    """
    Constructs an Ultralytics-compatible weighted training manifest (train_irt.txt)
    and a corresponding dataset YAML file (e.g., SSDD_IRT.yaml).

    :param base_dataset: Name of the base dataset in globals.DATASETS (default 'SSDD').
    :param base_yaml_path: Path to the existing baseline YAML file (default 'SSDD.yaml').
    :param output_dataset_name: Stem for the new YAML file (default 'SSDD_IRT').
    :param weights_df: Weights DataFrame (used when called directly by export_irt_training_coresets; default None).
    :param weights_csv_path: Path to weights CSV (alternative for generating YAML from saved weights CSV).

    """
    if base_yaml_path is None:
        base_yaml_path = Path(f"{base_dataset}.yaml")
    else:
        base_yaml_path = Path(base_yaml_path)

    if not base_yaml_path.exists():
        raise FileNotFoundError(
            f"Base YAML file '{base_yaml_path}' not found in {Path.cwd()}."
        )

    if weights_df is None:
        if weights_csv_path is None:
            weights_csv_path = OUTPUT_DIR / f"CIRT_logit_sdt_{base_dataset}" / f"irt_train_image_weights_and_coresets_{base_dataset.lower()}.csv"
        else:
            weights_csv_path = Path(weights_csv_path)

        if not weights_csv_path.exists():
            raise FileNotFoundError(
                f"IRT weights CSV not found at '{weights_csv_path}'. "
            )
        df_weights = pd.read_csv(weights_csv_path)
    else:
        df_weights = weights_df

    # 1. Load the baseline YAML configuration
    with open(base_yaml_path, "r", encoding="utf-8") as f:
        yaml_cfg: dict = yaml.safe_load(f)

    # 2. Locate the training images directory from YAML or globals.DATASETS
    train_entry = yaml_cfg.get("train", "")
    yaml_root = Path(yaml_cfg.get("path", base_yaml_path.parent))
    candidate_train_dir = Path(train_entry)
    if not candidate_train_dir.is_absolute():
        if (yaml_root / candidate_train_dir).exists():
            candidate_train_dir = yaml_root / candidate_train_dir
        elif (base_yaml_path.parent / candidate_train_dir).exists():
            candidate_train_dir = base_yaml_path.parent / candidate_train_dir

    if not candidate_train_dir.is_dir():
        # Fallback to globals.DATASETS path
        fallback_dir = (
            DATASETS.get(base_dataset, {})
            .get("splits", {})
            .get("train", {})
            .get("unspecified", {})
            .get("images", f"./datasets/{base_dataset}/train/images")
        )
        candidate_train_dir = Path(fallback_dir)

    train_img_dir = candidate_train_dir.resolve()
    if not train_img_dir.is_dir():
        raise NotADirectoryError(f"Could not locate training images directory: {train_img_dir}")

    # 3. Load the IRT repeat weights per training image
    weight_map: dict[str, int] = dict(
        zip(
            df_weights["image_fname"].astype(str),
            df_weights["Recommended_Sample_Repeat_Weight"].astype(int)
        )
    )

    # 4. Enumerate all training images and repeat each path according to its IRT weight
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    all_train_imgs = sorted(
        [p for p in train_img_dir.iterdir() if p.is_file() and p.suffix.lower() in valid_exts]
    )

    if len(all_train_imgs) == 0:
        raise RuntimeError(f"No training images found in {train_img_dir}")

    weighted_lines: list[str] = []
    counts_by_weight = {1: 0, 2: 0, 3: 0}

    for img_path in all_train_imgs:
        # Default to weight 1 for any background-only image or image not in weight_map
        repeat_w = int(weight_map.get(img_path.name, 1))
        repeat_w = max(1, min(repeat_w, 5))
        counts_by_weight[repeat_w] = counts_by_weight.get(repeat_w, 0) + 1

        resolved_str = str(img_path.resolve())
        for _ in range(repeat_w):
            weighted_lines.append(resolved_str)

    # 5. Write train_irt.txt next to the dataset's train directory
    manifest_path = (train_img_dir.parent / f"train_{output_dataset_name.lower()}.txt").resolve()
    with open(manifest_path, "w", encoding="utf-8") as f:
        f.write("\n".join(weighted_lines) + "\n")

    # Remove any stale labels.cache so Ultralytics rebuilds the cache with the new sample counts
    stale_cache = train_img_dir.parent / "labels.cache"
    if stale_cache.exists():
        stale_cache.unlink()

    # 6. Write the new SSDD_IRT.yaml pointing 'train:' to the weighted .txt manifest
    new_yaml_cfg = yaml_cfg.copy()
    new_yaml_cfg["train"] = str(manifest_path)

    out_yaml_path = base_yaml_path.parent / f"{output_dataset_name}.yaml"
    with open(out_yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(new_yaml_cfg, f, sort_keys=False)

    print(
        f"[IRT Setup] Created '{manifest_path.name}' with {len(weighted_lines)} weighted entries "
        f"from {len(all_train_imgs)} unique training images "
        f"(1x: {counts_by_weight.get(1, 0)}, 2x: {counts_by_weight.get(2, 0)}, 3x: {counts_by_weight.get(3, 0)})."
    )
    print(f"[IRT Setup] Saved Ultralytics dataset config to: {out_yaml_path.resolve()}")


def export_irt_training_coresets(cirt_dir: Path | str, chars_file: Path | str, analyze: str, base_yaml_path: str | Path | None = None):
    """
    Loads all CIRT evaluations, 4PL target parameters, physical characteristics, and
    pre-computed EIRT/regime tables for a single dataset (`SSDD` or `HRSID`), performing
    exact test-split Mean-Sigma equating for both b and a.
    """

    if base_yaml_path is None:
        base_yaml_path = Path(f"{analyze}.yaml")
    else:
        base_yaml_path = Path(base_yaml_path)

    if not base_yaml_path.exists():
        raise FileNotFoundError(
            f"Base YAML file '{base_yaml_path}' not found in {Path.cwd()}."
        )

    cirt_dir = Path(cirt_dir)
    chars_path = Path(chars_file)

    df_chars = load_with_id(chars_path, analyze=analyze).reset_index()

    param_files = sorted(glob(str(cirt_dir / "cirt_target_parameters_*.csv")))

    loaded_params: dict[str, pd.DataFrame] = {}
    for fpath in param_files:
        m_tag = Path(fpath).name.replace("cirt_target_parameters_", "").replace(".csv", "")
        if m_tag.endswith("_irt"):
            continue
        df_p = pd.read_csv(fpath)
        if "CIRT_Logit_Difficulty_b" in df_p.columns:
            canon_name, _ = get_arch_info(m_tag)
            loaded_params[canon_name] = df_p

    if not loaded_params:
        raise RuntimeError(f"[{analyze}] Missing CIRT evaluation or parameter CSVs in {cirt_dir}")

    # Build raw matrices across all targets
    b_raw_all = pd.DataFrame({m: df.set_index("id")["CIRT_Logit_Difficulty_b"] for m, df in loaded_params.items()})

    # Full-dataset consensus (for training coreset export)
    b_eq_all = (b_raw_all - b_raw_all.mean(axis=0)) / (b_raw_all.std(axis=0) + 1e-8)
    df_consensus_all = pd.DataFrame({
        "id": b_eq_all.index,
        "Consensus_Equated_b": b_eq_all.mean(axis=1).values,
    })

    df_full = pd.merge(df_consensus_all, df_chars, on="id", how="inner")

    df_train = df_full[df_full["split"].str.lower() == "train"].copy()

    df_img = df_train.groupby("image_fname", as_index=False).agg(
        Num_Ships=("id", "count"),
        Max_Equated_b=("Consensus_Equated_b", "max"),
    )
    q50_b = df_img["Max_Equated_b"].quantile(0.50)
    q80_b = df_img["Max_Equated_b"].quantile(0.80)
    df_img["Recommended_Sample_Repeat_Weight"] = np.where(
        df_img["Max_Equated_b"] >= q80_b, 3,
        np.where(df_img["Max_Equated_b"] >= q50_b, 2, 1),
    )

    out_csv = cirt_dir / f"irt_train_image_weights_and_coresets_{analyze.lower()}.csv"
    df_img.to_csv(out_csv, index=False)
    print(f"[{analyze}] Exported IRT training coreset weights to: {out_csv}")

    build_irt_weighted_dataset_yaml(
        base_dataset=analyze,
        base_yaml_path=f"{analyze}.yaml",
        output_dataset_name=f"{analyze}_IRT",
        weights_df=df_img
    )


if __name__ == "__main__":
    for ds in DATASETS.keys():
        ds_cirt_dir = OUTPUT_DIR / f"CIRT_logit_sdt_{ds}"
        ds_chars = DATA_DIR / f"{ds}_chars.feather"
        export_irt_training_coresets(cirt_dir=ds_cirt_dir, chars_file=ds_chars, analyze=ds)

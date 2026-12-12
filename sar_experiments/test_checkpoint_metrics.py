import argparse
import csv
import gc
import os
from pathlib import Path

# Prevent CUDA allocator fragmentation across 500+ sequential checkpoints
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import pandas as pd
import torch
from dotenv import load_dotenv
from tqdm import tqdm
from ultralytics import YOLO

from irtxai.globals import ARCHITECTURES, DATASETS, DEFAULT_NANO_ARCHS

load_dotenv()

DATA_DIR: Path = Path.cwd() / os.getenv("DATA_DIR", "data")
RUNS_DIR: Path = Path.cwd() / os.getenv("RUNS_DIR", "runs")

PROJ = "sarship"
METRIC_NAMES = ("mAP50", "mAP50-95", "Precision", "Recall", "F1", "ms/image")


def get_checkpoint_paths(
    architecture: str,
    trained_on: str,
    proj: str = PROJ,
    epochs: int = 500,
    checkpoint_dir: Path | None = None,
) -> dict[str, Path]:
    """
    Returns an ordered dictionary mapping '{architecture.lower()}_{trained_on}_epoch{epoch}'
    to its existing .pt checkpoint path.
    """
    base_dir = (
        Path(checkpoint_dir)
        if checkpoint_dir is not None
        else (RUNS_DIR / "detect" / proj / f"{architecture}_{trained_on}" / "weights")
    )
    checkpoint_paths: dict[str, Path] = {}
    for epoch in range(epochs):
        checkpoint_name = f"{architecture.lower()}_{trained_on}_epoch{epoch}"
        checkpoint_path = base_dir / f"epoch{epoch}.pt"
        if checkpoint_path.is_file():
            checkpoint_paths[checkpoint_name] = checkpoint_path
    return checkpoint_paths


def build_wide_fieldnames(testing_datasets: list[str]) -> list[str]:
    """Builds exact column order expected by `continuous_irt.py` and `compare_irt_training_experiment.py`."""
    cols = ["checkpoints"]
    for ds in testing_datasets:
        for metric in METRIC_NAMES:
            cols.append(f"{metric}_{ds}")
    return cols


def evaluate_checkpoint_across_datasets(
    checkpoint_name: str,
    checkpoint_path: Path,
    testing_datasets: list[str],
    imgsz: int = 800,
    device: int | str = 0,
    batch_size: int = 10,
) -> dict[str, str | float]:
    """
    Loads `checkpoint_path` ONCE and evaluates it across all `testing_datasets`, returning
    a single complete wide row ready to append to the master metrics CSV.
    """
    row: dict[str, str | float] = {"checkpoints": checkpoint_name}
    model = YOLO(checkpoint_path)

    try:
        for test_set in testing_datasets:
            metrics = model.val(
                data=f"{test_set}.yaml",
                split="test",
                imgsz=imgsz,
                device=device,
                batch=batch_size,
                conf=0.001,
                iou=0.70,
                max_det=300,
                plots=False,
                visualize=False,
                save_txt=False,
                save_conf=False,
                verbose=False,
            )
            row[f"mAP50_{test_set}"] = float(metrics.box.map50)
            row[f"mAP50-95_{test_set}"] = float(metrics.box.map)
            row[f"Precision_{test_set}"] = float(metrics.box.p[0]) if len(metrics.box.p) > 0 else 0.0
            row[f"Recall_{test_set}"] = float(metrics.box.r[0]) if len(metrics.box.r) > 0 else 0.0
            row[f"F1_{test_set}"] = float(metrics.box.f1[0]) if len(metrics.box.f1) > 0 else 0.0
            row[f"ms/image_{test_set}"] = float(sum(metrics.speed.values()))
            del metrics
    finally:
        if hasattr(model, "validator"):
            model.validator = None
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return row


def test_checkpoints(
    architectures: list[str] | None = None,
    training_datasets: list[str] | None = None,
    testing_datasets: list[str] | None = None,
    epochs: int = 500,
    results_dir: str | Path = DATA_DIR,
    checkpoints_dir: str | Path | None = None,
    proj: str = PROJ,
    imgsz: int = 800,
    batch_size: int = 10,
    device: int | str = 0,
) -> None:
    """
    Evaluates all saved checkpoints across `testing_datasets` and streams complete wide rows
    directly into `results_dir / f'yolo_trained_on_{trained_on.lower()}_checkpoint_metrics.csv'`
    and should be crash-safe for a per-checkpoint resume.
    """
    if architectures is None:
        architectures = list(ARCHITECTURES.keys())
    if training_datasets is None:
        training_datasets = list(DATASETS.keys())
    if testing_datasets is None:
        testing_datasets = [*DATASETS.keys(), "LS-SSDD"]

    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    fieldnames = build_wide_fieldnames(testing_datasets)

    for trained_on in training_datasets:
        master_csv = results_dir / f"yolo_trained_on_{trained_on.lower()}_checkpoint_metrics.csv"

        if master_csv.is_file():
            existing_df = pd.read_csv(master_csv, usecols=["checkpoints"])
            completed = set(existing_df["checkpoints"].astype(str).str.lower())
        else:
            completed = set()
            with open(master_csv, "w", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=fieldnames).writeheader()

        for arch in (arch_prog := tqdm(architectures, desc=f"Testing {trained_on}")):
            arch_prog.set_description(f"Metrics: {arch} ({trained_on})")
            ckpt_paths = get_checkpoint_paths(
                architecture=arch,
                trained_on=trained_on,
                proj=proj,
                epochs=epochs,
                checkpoint_dir=Path(checkpoints_dir) if checkpoints_dir is not None else None,
            )
            if not ckpt_paths:
                continue

            for ckpt_name, ckpt_path in (ckpt_prog := tqdm(ckpt_paths.items(), desc=arch, leave=False)):
                if ckpt_name.lower() in completed:
                    continue

                ckpt_prog.set_description(ckpt_name)
                row = evaluate_checkpoint_across_datasets(
                    checkpoint_name=ckpt_name,
                    checkpoint_path=ckpt_path,
                    testing_datasets=testing_datasets,
                    imgsz=imgsz,
                    device=device,
                    batch_size=batch_size,
                )
                with open(master_csv, "a", newline="", encoding="utf-8") as f:
                    csv.DictWriter(f, fieldnames=fieldnames).writerow(row)
                completed.add(ckpt_name.lower())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Systematic wide-format checkpoint metrics evaluation.")
    parser.add_argument("--IRT", action="store_true", help="IRT-weighted nano/tiny model metrics evaluation.")
    args = parser.parse_args()

    test_ds = [*DATASETS.keys(), "LS-SSDD"]

    if args.IRT:
        test_archs = DEFAULT_NANO_ARCHS
        train_ds = [f"{d}_IRT" for d in DATASETS.keys()]
        project = "sarship-irt"
    else:
        test_archs = list(ARCHITECTURES.keys())
        train_ds = list(DATASETS.keys())
        project = "sarship"

    test_checkpoints(
        architectures=test_archs,
        training_datasets=train_ds,
        testing_datasets=test_ds,
        proj=project,
    )
import os
import argparse
from pathlib import Path
from dotenv import load_dotenv
from torch.cuda import empty_cache
from ultralytics import YOLO

from irtxai.globals import DATASETS, ARCHITECTURES, DEFAULT_NANO_ARCHS
from irtxai.generate_irt_weighted_ds import build_irt_weighted_dataset_yaml

load_dotenv()

OUTPUT_DIR: Path = Path.cwd() / os.getenv("OUTPUT_DIR", "OUTPUT")
DATA_DIR: Path = Path.cwd() / os.getenv("DATA_DIR", "data")
RUNS_DIR: Path = Path.cwd() / os.getenv("RUNS_DIR", "runs")

PROJ = 'sarship'


def train(
    architecture: str,
    train_on: str,
    epochs: int = 500,
    patience: int = 0,
    imgsz: int = 800,
    plots: bool = True,
    val: bool = True,
    batch: int = 10,
    workers: int = 10,
    cache: bool = True,
    project: str | None = None
):
    """
    Runs YOLO training for a specified architecture and dataset YAML.
    """
    if not project:
        project = PROJ

    # If training on an IRT-weighted dataset (e.g. 'SSDD_IRT'), ensure the YAML and .txt exist
    yaml_file = Path(f"{train_on}.yaml")
    if train_on.upper().endswith("_IRT") and not yaml_file.exists():
        base_ds = train_on[:-4]  # e.g. 'SSDD_IRT' -> 'SSDD'
        build_irt_weighted_dataset_yaml(
            base_dataset=base_ds,
            output_dataset_name=train_on
        )

    empty_cache()
    modelname = f"{architecture.lower()}.pt"
    model = YOLO(modelname)

    model.train(
        data=f'{train_on}.yaml',
        pretrained=True,
        epochs=epochs,
        imgsz=imgsz,
        plots=plots,
        val=val,
        optimizer='AdamW',
        close_mosaic=350,
        patience=patience,
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.0,
        degrees=0,
        scale=0.5,
        fliplr=0.5,
        flipud=0.5,
        cos_lr=True,
        lr0=0.001,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        save_period=1,
        batch=batch,
        workers=workers,
        cache=cache,
        project=str(RUNS_DIR / "detect" / project),
        name=f'{architecture}_{train_on}'
    )


def run_training(
    archs: list[str] | None = None,
    training_datasets: list[str] | None = None,
    epochs: int = 500,
    patience: int = 0,
    imgsz: int = 800,
    plots: bool = True,
    val: bool = True,
    batch: int = 10,
    workers: int = 10,
    cache: bool = True,
    project: str | None = None
):
    """
    Organises YOLO training runs for multiple architectures and datasets.
    """
    if not project:
        project = PROJ

    if not archs:
        archs = [a for a in ARCHITECTURES.keys()]

    if not training_datasets:
        training_datasets = [d for d in DATASETS.keys()]

    # Pre-generate any missing IRT-weighted YAML and .txt manifest before starting the loop
    for training_dataset in training_datasets:
        yaml_file = Path(f"{training_dataset}.yaml")
        if training_dataset.upper().endswith("_IRT") and not yaml_file.exists():
            base_ds = training_dataset[:-4]
            build_irt_weighted_dataset_yaml(
                base_dataset=base_ds,
                output_dataset_name=training_dataset
            )

    for training_dataset in training_datasets:
        for arch in archs:
            train(
                arch,
                training_dataset,
                epochs=epochs,
                patience=patience,
                imgsz=imgsz,
                plots=plots,
                val=val,
                batch=batch,
                workers=workers,
                cache=cache,
                project=project
            )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Systematic YOLO model trainer")
    parser.add_argument("--IRT", action="store_true", help="IRT-weighted nano/tiny model training.")
    args = parser.parse_args()

    if args.IRT:
        architectures = DEFAULT_NANO_ARCHS
        train_ds = [f"{d}_IRT" for d in DATASETS.keys()]
        proj="sarship-irt"
    else:
        architectures = [a for a in ARCHITECTURES.keys()]
        train_ds = [d for d in DATASETS.keys()]
        proj="sarship"
    run_training(archs=architectures, training_datasets=train_ds, project=proj)

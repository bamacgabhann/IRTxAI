import re
from pathlib import Path
import numpy as np
import pandas as pd


def generate_deterministic_id(df: pd.DataFrame, analyze: str = 'SSDD') -> pd.DataFrame:
    """
    Generates a deterministic string identifier for the target objects by filename and spatial rank.
    :param df: pd.DataFrame, dataframe to which the unique identifier will be added
    :param analyze: str, name of the dataset being analyzed (used in identifier)
    :return: pd.DataFrame, dataframe with deterministic string identifier as the index
    """
    # Dataframe must contain column with image filename
    if 'image_fname' not in df.columns or 'norm_bbox' not in df.columns:
        if 'image_path' in df.columns:
            df = df.rename(columns={'image_path': 'image_fname'})
        if 'gt_bbox' in df.columns:
            df = df.rename(columns={'gt_bbox': 'norm_bbox'})
            if 'image_fname' not in df.columns or 'norm_bbox' not in df.columns:
                raise KeyError("Unable to generate deterministic string identifier without 'image_fname' and 'norm_bbox'.")

    df['nxmin'] = [l[0] for l in df['norm_bbox']]
    df['nymin'] = [l[1] for l in df['norm_bbox']]
    df = df.sort_values(by=['image_fname', 'nxmin', 'nymin'], axis=0, ascending=True, ignore_index=True)
    image_basename = df['image_fname'].str.lstrip('0').str.split('.').str[0]
    spatial_ranks = df.groupby('image_fname').cumcount() + 1
    df['id'] = f"{analyze}_" + image_basename + "_" + spatial_ranks.astype(str)
    df = df.drop(['nxmin', 'nymin'], axis=1)
    return df.set_index('id') # Should be reset for save or merge, but indexing first makes it the first column


def ensure_checkpoint_index(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensures that a dataframe has a deterministic string identifier index.
    :param df: pd.DataFrame, dataframe to check for the unique identifier (adding and/or setting as index if not)
    :param analyze: str, name of the dataset being analyzed (used in identifier)
    :return: pd.DataFrame|None, dataframe with deterministic id index, or None if not found and unable to add.
    """
    if df.index.name == 'checkpoint':
        return df
    elif 'checkpoint' in df.columns:
        return df.set_index('checkpoint')
    else:
        raise KeyError("Unable to set checkpoint index.")


def ensure_deterministic_id(df: pd.DataFrame, analyze: str = 'SSDD') -> pd.DataFrame:
    """
    Ensures that a dataframe has a deterministic string identifier index.
    :param df: pd.DataFrame, dataframe to check for the unique identifier (adding and/or setting as index if not)
    :param analyze: str, name of the dataset being analyzed (used in identifier)
    :return: pd.DataFrame|None, dataframe with deterministic id index, or None if not found and unable to add.
    """
    if df.index.name == 'id':
        return df
    elif 'id' in df.columns:
        return df.set_index('id')
    else:
        return generate_deterministic_id(df, analyze)


def load_data_file(file: str|Path) -> pd.DataFrame:
    """
    Loads a dataframe from a feather or CSV file and ensures the presence of a deterministic string identifier
    to be used for merging with another dataframe, attempting to generate this if not already present.
    :param file: str, path to the feather or CSV file
    :return: pd.DataFrame, dataframe with deterministic string identifier as the index
    """
    if not (f := Path(file)).is_file():
        raise FileNotFoundError(f"File {file} not found.")

    if f.suffix == '.feather':
        return pd.read_feather(f)
    elif f.suffix == '.csv':
        return pd.read_csv(f)
    else:
        raise ValueError(f"Unsupported file type '{f.suffix}'. Expected .feather or .csv")


def load_with_checkpoint_index(file: str|Path) -> pd.DataFrame:
    """
    Loads a dataframe from a feather or CSV file and ensures the presence of a deterministic string identifier
    to be used for merging with another dataframe, attempting to generate this if not already present.
    :param file: str, path to the feather or CSV file
    :return: pd.DataFrame, dataframe with deterministic string identifier as the index
    """
    df: pd.DataFrame = load_data_file(file)
    return ensure_checkpoint_index(df)


def load_with_id(file: str|Path, analyze: str = 'SSDD') -> pd.DataFrame:
    """
    Loads a dataframe from a feather or CSV file and ensures the presence of a deterministic string identifier
    to be used for merging with another dataframe, attempting to generate this if not already present.
    :param file: str, path to the feather or CSV file
    :param analyze: str, name of the dataset being analyzed (used in identifier)
    :return: pd.DataFrame, dataframe with deterministic string identifier as the index
    """
    df: pd.DataFrame = load_data_file(file)
    return ensure_deterministic_id(df, analyze=analyze)


def load_and_merge_on_id(file1: str|Path, file2: str|Path, analyze: str = 'SSDD'):
    """
    Loads and merges two files as dataframes using the deterministic string identifiers.
    Generates the deterministic string identifier from the image filename and bbox columns, if not present.
    :param file1: str|Path, CSV or Feather file to be loaded and merged
    :param file2: str|Path, CSV or Feather file to be loaded and merged
    :param analyze: str, name of the dataset being analyzed (used in identifier)
    : return: pd.DataFrame, merged dataframe (dropping duplicate columns) with deterministic string identifier as the index
    """
    df1: pd.DataFrame = load_with_id(file1, analyze=analyze)
    df2: pd.DataFrame = load_with_id(file2, analyze=analyze)

    # Identify any duplicate columns to drop
    overlap_cols = df1.columns.intersection(df2.columns)

    # Join on unique deterministic id index
    return df1.join(df2.drop(columns=overlap_cols), how='inner')


def extract_epoch_num(checkpoint_name: str) -> int:
    """Extracts the integer epoch index from a checkpoint string like 'yolov8n_ssdd_epoch342'."""
    if "epoch" in checkpoint_name:
        try:
            return int(checkpoint_name.split("epoch")[-1])
        except ValueError:
            return -1
    return -1


def parse_family_and_scale(arch_name: str) -> tuple[str, str]:
    """Splits an architecture name like 'YOLOv10x' or 'YOLO11n' into (Family, Scale)."""
    m = re.match(r"^(YOLOv?\d+)([a-z])$", arch_name)
    if m:
        return m.group(1), m.group(2)
    return arch_name, ""


def compute_4pl_item_information(theta: np.ndarray, a: float, b: float, c: float, d: float) -> np.ndarray:
    """
    Computes the continuous 4PL Fisher Item Information Function I_i(theta):
        I_i(theta) = [ (dP_i / dtheta)^2 ] / [ P_i(theta) * (1 - P_i(theta)) ]
    """
    exponent = np.clip(-a * (theta - b), -100.0, 100.0)
    sig = 1.0 / (1.0 + np.exp(exponent))
    span = np.maximum(d - c, 1e-4)
    p = np.clip(c + span * sig, 1e-4, 1.0 - 1e-4)
    dp_dtheta = a * span * sig * (1.0 - sig)
    return (dp_dtheta ** 2) / (p * (1.0 - p))




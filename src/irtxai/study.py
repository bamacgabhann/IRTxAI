"""Optional Layer-3 ``IRTStudy`` facade and lightweight domain-schema registry for ``irtxai``.

Gives experiment pipelines a clean, ergonomic OOP workflow driven by a single validated
YAML config (``IRTStudy.from_yaml("study.yaml")``) while keeping 100% of the statistical
math inside the stateless Layer-1/Layer-2 modules (``discount``, ``cirt``, ``equating``,
``eirt``).

Compatible with Python >= 3.10.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from irtxai.core.cirt import CIRTResult, ContinuousIRT
from irtxai.core.discount import DiscountResult, apply_epistemic_discount
from irtxai.eirt.engine import EIRTResult, ExplanatoryIRT
from irtxai.schemas import FeatureSchema, StudyConfig

# Lightweight schema registry populated by domain plugins or external users
_SCHEMA_REGISTRY: dict[str, FeatureSchema] = {}

# Metadata columns automatically separated from numeric subject columns in wide response tables
_DEFAULT_ITEM_META_COLS: frozenset[str] = frozenset({
    "item_id",
    "id",
    "coco_ann_id",
    "coco_image_id",
    "image_fname",
    "image_id",
    "split",
    "location_type",
    "norm_bbox",
    "gt_bbox",
    "class_name",
    "category_id",
})

_EPOCH_COL_PATTERN = re.compile(r"^([A-Za-z0-9\-]+?)_(?:.+?_)?epoch(\d+)$", re.IGNORECASE)


def register_schema(schema: FeatureSchema, *, name: str | None = None, overwrite: bool = True) -> None:
    """Registers a :class:`FeatureSchema` by name for lookup in ``StudyConfig.schema_name``."""
    key = (name or schema.name).strip().lower()
    if not overwrite and key in _SCHEMA_REGISTRY:
        raise KeyError(f"Schema '{key}' is already registered.")
    _SCHEMA_REGISTRY[key] = schema


def get_schema(name: str) -> FeatureSchema:
    """Retrieves a registered :class:`FeatureSchema` by case-insensitive key."""
    key = name.strip().lower()
    if key not in _SCHEMA_REGISTRY:
        # Lazily load built-in SAR, optical, and multispectral domain presets once
        try:
            import irtxai.domains  # noqa: F401
        except Exception:
            pass
    if key not in _SCHEMA_REGISTRY:
        avail = sorted(_SCHEMA_REGISTRY.keys())
        raise KeyError(f"Unknown FeatureSchema '{name}'. Registered schemas: {avail}")
    return _SCHEMA_REGISTRY[key]


def list_schemas() -> list[str]:
    """Returns all registered :class:`FeatureSchema` keys."""
    try:
        import irtxai.domains  # noqa: F401
    except Exception:
        pass
    return sorted(_SCHEMA_REGISTRY.keys())


def read_table(path: str | Path) -> pd.DataFrame:
    """Reads a Feather, Parquet, or CSV table cleanly by file extension."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Table file not found: {p}")
    ext = p.suffix.lower()
    if ext == ".feather":
        return pd.read_feather(p)
    if ext in {".parquet", ".pq"}:
        return pd.read_parquet(p)
    if ext == ".csv":
        return pd.read_csv(p)
    raise ValueError(f"Unsupported table format '{ext}' for {p}. Expected .feather, .parquet, or .csv.")


def split_wide_responses_and_meta(
    df_raw: pd.DataFrame,
    *,
    id_col: str | None = None,
    extra_meta_cols: set[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separates a wide Feather/Parquet response table into ``(responses_df, items_meta_df)``.

    Also automatically pivots tidy long-format tables containing
    ``(item_id, subject_id, response)`` into wide format.
    """
    # Tidy long-format adapter
    if {"item_id", "subject_id", "response"}.issubset(df_raw.columns):
        wide = df_raw.pivot(index="item_id", columns="subject_id", values="response")
        wide.index = wide.index.astype(str)
        wide.columns = [str(c) for c in wide.columns]
        meta_cols = [c for c in df_raw.columns if c not in {"subject_id", "response"}]
        meta = df_raw[meta_cols].drop_duplicates(subset=["item_id"]).set_index("item_id").reindex(wide.index)
        return wide.astype(np.float32), meta.reset_index()

    df = df_raw.copy()
    resolved_id = id_col
    if resolved_id is None:
        for cand in ("item_id", "id"):
            if cand in df.columns:
                resolved_id = cand
                break

    if resolved_id is not None and resolved_id in df.columns:
        item_ids = df[resolved_id].astype(str)
    else:
        item_ids = pd.Series(df.index.astype(str), index=df.index)

    known_meta = set(_DEFAULT_ITEM_META_COLS)
    if extra_meta_cols:
        known_meta |= extra_meta_cols
    if resolved_id is not None:
        known_meta.add(resolved_id)

    meta_cols: list[str] = []
    subj_cols: list[str] = []
    for col in df.columns:
        if col in known_meta or not pd.api.types.is_numeric_dtype(df[col]):
            meta_cols.append(col)
        else:
            subj_cols.append(col)

    if not subj_cols:
        raise ValueError(
            f"No numeric subject response columns detected. Columns found: {list(df.columns[:12])}"
        )

    responses_df = df[subj_cols].copy()
    responses_df.index = item_ids.to_numpy()
    responses_df.index.name = "item_id"

    items_meta_df = df[meta_cols].copy()
    if "item_id" not in items_meta_df.columns:
        items_meta_df.insert(0, "item_id", item_ids.to_numpy())
    items_meta_df = items_meta_df.reset_index(drop=True)
    return responses_df, items_meta_df


def infer_subjects_meta_from_columns(columns: list[str]) -> pd.DataFrame:
    """Infers ``(subject_id, model_name, epoch)`` from standard ``{arch}_{tag}_epoch{n}`` column names."""
    rows: list[dict[str, Any]] = []
    any_epoch = False
    for col in columns:
        m = _EPOCH_COL_PATTERN.match(str(col))
        if m:
            any_epoch = True
            rows.append({
                "subject_id": str(col),
                "model_name": str(m.group(1)),
                "epoch": int(m.group(2)),
            })
        else:
            rows.append({
                "subject_id": str(col),
                "model_name": str(col),
                "epoch": np.nan,
            })
    df_meta = pd.DataFrame(rows)
    if not any_epoch:
        df_meta = df_meta.drop(columns=["epoch"])
    return df_meta


class IRTStudy:
    """Optional Layer-3 orchestrator binding :class:`StudyConfig` and :class:`FeatureSchema`.

    All heavy computation is delegated to the pure Layer-1/Layer-2 engines
    (:func:`apply_epistemic_discount`, :class:`ContinuousIRT`, :class:`ExplanatoryIRT`).
    """

    def __init__(
        self,
        config: StudyConfig,
        *,
        schema: FeatureSchema | None = None,
    ) -> None:
        self.config = config
        self.schema = self._resolve_schema(schema)
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Lazily populated caches
        self._raw_responses: pd.DataFrame | None = None
        self._items_meta: pd.DataFrame | None = None
        self._subjects_meta: pd.DataFrame | None = None
        self._characteristics: pd.DataFrame | None = None

        self.discount_result: DiscountResult | None = None
        self.cirt_result: CIRTResult | None = None
        self.eirt_result: EIRTResult | None = None

    @classmethod
    def from_yaml(
        cls,
        path: str | Path,
        *,
        schema: FeatureSchema | None = None,
        expand_env: bool = True,
    ) -> IRTStudy:
        """Instantiates an :class:`IRTStudy` directly from a validated YAML file."""
        cfg = StudyConfig.from_yaml(path, expand_env=expand_env)
        return cls(config=cfg, schema=schema)

    def _resolve_schema(self, explicit_schema: FeatureSchema | None) -> FeatureSchema | None:
        if explicit_schema is not None:
            return explicit_schema
        if self.config.schema_yaml is not None:
            return FeatureSchema.from_yaml(self.config.schema_yaml)
        if self.config.schema_name is not None:
            return get_schema(self.config.schema_name)
        return None

    def _ensure_inputs_loaded(self) -> None:
        if self._raw_responses is not None:
            return
        df_raw = read_table(self.config.responses_path)
        id_col = self.schema.id_col if self.schema is not None else None
        self._raw_responses, self._items_meta = split_wide_responses_and_meta(df_raw, id_col=id_col)

        if self.config.subjects_meta_path is not None and Path(self.config.subjects_meta_path).is_file():
            self._subjects_meta = read_table(self.config.subjects_meta_path)
        else:
            self._subjects_meta = infer_subjects_meta_from_columns(list(self._raw_responses.columns))

    def _build_eval_mask(self) -> np.ndarray | None:
        assert self._items_meta is not None
        eval_split = self.config.eval_split
        split_col = self.schema.split_col if self.schema is not None else "split"
        if eval_split is None or split_col not in self._items_meta.columns:
            return None
        mask = (
            self._items_meta[split_col].astype(str).str.strip().str.lower()
            == eval_split.strip().lower()
        ).to_numpy(dtype=bool)
        if not np.any(mask):
            raise ValueError(
                f"eval_split='{eval_split}' matched 0 rows in column '{split_col}'."
            )
        return mask

    def run_discount(self, *, save: bool = True) -> DiscountResult:
        """Runs Stage 1 Logit-SDT Epistemic Discount and optionally saves diagnostic CSVs."""
        self._ensure_inputs_loaded()
        assert self._raw_responses is not None and self._subjects_meta is not None

        eval_mask = self._build_eval_mask()
        group_col = "model_name" if self.config.cirt.pool_mode == "longitudinal" else None
        order_col = "epoch" if (self.config.cirt.pool_mode == "longitudinal" and "epoch" in self._subjects_meta.columns) else None

        res = apply_epistemic_discount(
            self._raw_responses,
            subjects_meta=self._subjects_meta,
            eval_mask=eval_mask,
            config=self.config.discount,
            group_col=group_col,
            order_col=order_col,
        )
        self.discount_result = res

        if save:
            disc_dir = self.output_dir / "discount"
            disc_dir.mkdir(parents=True, exist_ok=True)
            res.csr_table.to_csv(disc_dir / "csr_trajectories.csv", index=False)
            res.summary.to_csv(disc_dir / "discount_summary.csv", index=False)
            res.discounted_responses.reset_index().to_feather(disc_dir / "discounted_responses.feather")

        return res

    def fit_cirt(self, *, save: bool = True, verbose: bool = True) -> CIRTResult:
        """Runs Stage 2 Continuous IRT on the discounted responses and persists item/subject tables."""
        if self.discount_result is None:
            self.run_discount(save=save)
        assert self.discount_result is not None and self._items_meta is not None and self._subjects_meta is not None

        eval_mask = self._build_eval_mask()
        group_col = "model_name" if self.config.cirt.pool_mode == "longitudinal" else None
        order_col = "epoch" if (self.config.cirt.pool_mode == "longitudinal" and "epoch" in self._subjects_meta.columns) else None

        cirt = ContinuousIRT(config=self.config.cirt)
        res = cirt.fit(
            self.discount_result.discounted_responses,
            subjects_meta=self._subjects_meta,
            items_meta=self._items_meta,
            eval_mask=eval_mask,
            group_col=group_col,
            order_col=order_col,
            verbose=verbose,
        )
        self.cirt_result = res

        if save:
            cirt_dir = self.output_dir / "cirt"
            cirt_dir.mkdir(parents=True, exist_ok=True)
            res.subject_evals.to_csv(cirt_dir / "subject_evaluations.csv", index=False)
            res.consensus_items.to_parquet(cirt_dir / "consensus_items.parquet", index=False)
            for grp, df_p in res.item_params.items():
                safe_grp = re.sub(r"[^A-Za-z0-9_.\-]+", "_", grp.lower())
                df_p.to_parquet(cirt_dir / f"item_params_{safe_grp}.parquet", index=False)

        return res

    def run_eirt(
        self,
        *,
        characteristics_df: pd.DataFrame | None = None,
        group_order: list[str] | None = None,
        group_to_family: dict[str, str] | None = None,
        family_order: list[str] | None = None,
        use_family_dif_layer3: bool = False,
        save: bool = True,
    ) -> EIRTResult:
        """Runs Stage 3 Explanatory IRT driven by ``self.schema`` and persists all outputs."""
        if self.schema is None:
            raise ValueError(
                "No FeatureSchema attached to this IRTStudy. Provide `schema=`, `schema_yaml`, or `schema_name`."
            )
        if self.cirt_result is None:
            self.fit_cirt(save=save)
        assert self.cirt_result is not None

        if characteristics_df is not None:
            df_chars = characteristics_df
        else:
            if self._characteristics is None:
                if self.config.characteristics_path is None:
                    raise ValueError(
                        "Provide `characteristics_df` or set `characteristics_path` in StudyConfig."
                    )
                self._characteristics = read_table(self.config.characteristics_path)
            df_chars = self._characteristics

        eirt = ExplanatoryIRT(schema=self.schema, config=self.config.eirt)
        res = eirt.fit(
            self.cirt_result,
            df_chars,
            eval_split=self.config.eval_split,
            group_order=group_order,
            group_to_family=group_to_family,
            family_order=family_order,
            use_family_dif_layer3=use_family_dif_layer3,
        )
        self.eirt_result = res

        if save:
            res.save(self.output_dir / "eirt")

        return res

    def run_all(
        self,
        *,
        group_order: list[str] | None = None,
        group_to_family: dict[str, str] | None = None,
        family_order: list[str] | None = None,
        use_family_dif_layer3: bool = False,
        verbose: bool = True,
    ) -> tuple[DiscountResult, CIRTResult, EIRTResult | None]:
        """Executes Discount -> CIRT -> (optional) EIRT in one call and writes validated config."""
        self.config.to_yaml(self.output_dir / "study_config_resolved.yaml")
        disc = self.run_discount(save=True)
        cirt = self.fit_cirt(save=True, verbose=verbose)
        eirt = None
        if self.schema is not None and self.config.characteristics_path is not None:
            eirt = self.run_eirt(
                group_order=group_order,
                group_to_family=group_to_family,
                family_order=family_order,
                use_family_dif_layer3=use_family_dif_layer3,
                save=True,
            )
        return disc, cirt, eirt
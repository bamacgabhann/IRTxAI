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

from irtxai.core.cirt import CIRTResult, ContinuousIRT, GlobalScaleAnchor
from irtxai.core.discount import DiscountResult, apply_epistemic_discount
from irtxai.eirt.engine import EIRTResult, ExplanatoryIRT
from irtxai.schemas import FeatureSchema, StudyConfig


def _build_cached_scale_anchor(cirt_cfg: Any) -> GlobalScaleAnchor:
    """Instantiates a valid placeholder GlobalScaleAnchor matching its exact dataclass fields."""
    from dataclasses import MISSING, fields

    kwargs: dict[str, Any] = {}
    for f in fields(GlobalScaleAnchor):
        if f.default is not MISSING or f.default_factory is not MISSING:
            continue
        if f.name in {"global_median", "median"}:
            kwargs[f.name] = 0.0
        elif f.name in {"global_sd", "sd"}:
            kwargs[f.name] = 1.0
        elif "warmup" in f.name or "dict" in str(f.type).lower():
            kwargs[f.name] = {}
        elif "eps" in f.name:
            kwargs[f.name] = float(getattr(cirt_cfg, "theta_eps", 0.01))
        elif "sat" in f.name or f.name.endswith("_z"):
            kwargs[f.name] = float(getattr(cirt_cfg, "outer_saturation_z", 2.8))
        elif "mode" in f.name:
            kwargs[f.name] = str(getattr(cirt_cfg, "pool_mode", "longitudinal"))
        else:
            kwargs[f.name] = None
    return GlobalScaleAnchor(**kwargs)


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
        """Instantiates a validated :class:`IRTStudy` directly from a YAML config file."""
        cfg = StudyConfig.from_yaml(path, expand_env=expand_env)
        return cls(cfg, schema=schema)

    def _resolve_schema(self, schema: FeatureSchema | None) -> FeatureSchema | None:
        if schema is not None:
            return schema
        if self.config.schema_yaml is not None:
            return FeatureSchema.from_yaml(self.config.schema_yaml)
        if self.config.schema_name is not None:
            return get_schema(self.config.schema_name)
        return None

    def _ensure_inputs_loaded(self) -> None:
        if self._raw_responses is not None and self._items_meta is not None and self._subjects_meta is not None:
            return

        df_raw = read_table(self.config.responses_path)
        id_col = self.schema.id_col if self.schema is not None else None
        responses_df, items_meta_df = split_wide_responses_and_meta(df_raw, id_col=id_col)
        self._raw_responses = responses_df
        self._items_meta = items_meta_df

        if self.config.subjects_meta_path is not None:
            subj_df = read_table(self.config.subjects_meta_path)
            if "subject_id" not in subj_df.columns:
                first_col = subj_df.columns[0]
                subj_df = subj_df.rename(columns={first_col: "subject_id"})
            subj_df["subject_id"] = subj_df["subject_id"].astype(str)
            self._subjects_meta = subj_df
        else:
            self._subjects_meta = infer_subjects_meta_from_columns(list(responses_df.columns))

    def _build_eval_mask(self) -> np.ndarray | None:
        if self.config.eval_split is None or self._items_meta is None:
            return None
        split_col = self.schema.split_col if self.schema is not None else "split"
        if split_col not in self._items_meta.columns:
            return None
        mask = (
            self._items_meta[split_col].astype(str).str.strip().str.lower()
            == self.config.eval_split.strip().lower()
        ).to_numpy(dtype=bool)
        return mask if np.any(mask) else None

    def run_discount(self, *, save: bool = True, reuse_cached: bool = False) -> DiscountResult:
        """Runs Stage 1 Logit-SDT Epistemic Discount (or loads cached outputs if requested)."""
        disc_dir = self.output_dir / "discount"
        disc_resp_p = disc_dir / "discounted_responses.feather"
        csr_p = disc_dir / "csr_trajectories.csv"
        sum_p = disc_dir / "discount_summary.csv"

        if reuse_cached and disc_resp_p.is_file() and csr_p.is_file() and sum_p.is_file():
            df_d = pd.read_feather(disc_resp_p)
            id_c = "item_id" if "item_id" in df_d.columns else df_d.columns[0]
            df_d[id_c] = df_d[id_c].astype(str)
            df_d = df_d.set_index(id_c)
            df_d.index.name = "item_id"
            res = DiscountResult(
                discounted_responses=df_d,
                csr_table=pd.read_csv(csr_p),
                summary=pd.read_csv(sum_p),
                config=self.config.discount,
            )
            self.discount_result = res
            return res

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
            disc_dir.mkdir(parents=True, exist_ok=True)
            res.csr_table.to_csv(csr_p, index=False)
            res.summary.to_csv(sum_p, index=False)
            res.discounted_responses.reset_index().to_feather(disc_resp_p)

        return res

    def fit_cirt(
        self,
        *,
        save: bool = True,
        verbose: bool = True,
        reuse_cached: bool = False,
    ) -> CIRTResult:
        """Runs Stage 2 Continuous IRT (or loads cached item/subject tables if requested)."""
        cirt_dir = self.output_dir / "cirt"
        ev_p = cirt_dir / "subject_evaluations.csv"
        cons_p = cirt_dir / "consensus_items.parquet"

        if reuse_cached and ev_p.is_file() and cons_p.is_file():
            df_ev = pd.read_csv(ev_p)
            df_cons = pd.read_parquet(cons_p)
            groups_found = list(dict.fromkeys(df_ev["group"].astype(str).tolist())) if "group" in df_ev.columns else []
            item_params: dict[str, pd.DataFrame] = {}
            all_present = bool(groups_found)
            for grp in groups_found:
                safe_grp = re.sub(r"[^A-Za-z0-9_.\-]+", "_", grp.lower())
                p_file = cirt_dir / f"item_params_{safe_grp}.parquet"
                if p_file.is_file():
                    item_params[grp] = pd.read_parquet(p_file)
                else:
                    all_present = False
                    break
            if all_present:
                if verbose:
                    print(f"[IRTStudy] Reusing cached CIRT results from {cirt_dir} ({len(item_params)} groups).")
                res = CIRTResult(
                    subject_evals=df_ev,
                    item_params=item_params,
                    consensus_items=df_cons,
                    scale_anchor=_build_cached_scale_anchor(self.config.cirt),
                    config=self.config.cirt,
                )
                self.cirt_result = res
                return res

        if self.discount_result is None:
            self.run_discount(save=save, reuse_cached=reuse_cached)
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
            cirt_dir.mkdir(parents=True, exist_ok=True)
            res.subject_evals.to_csv(ev_p, index=False)
            res.consensus_items.to_parquet(cons_p, index=False)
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
        reuse_cached: bool = False,
    ) -> tuple[DiscountResult, CIRTResult, EIRTResult | None]:
        """Executes Discount -> CIRT -> (optional) EIRT in one call and writes validated config."""
        self.config.to_yaml(self.output_dir / "study_config_resolved.yaml")
        disc = self.run_discount(save=True, reuse_cached=reuse_cached)
        cirt = self.fit_cirt(save=True, verbose=verbose, reuse_cached=reuse_cached)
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
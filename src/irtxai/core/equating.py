"""Mean-Sigma scale equating, cross-model reliability, and Equated DIF for ``irtxai``.

Places item parameters estimated independently across multiple models/architectures onto a
common standardized difficulty scale strictly over the unseen evaluation split:

.. math::
    \\tilde{b}_{i,m} = \\frac{b_{i,m} - \\mu_{b,m}}{\\sigma_{b,m}}, \\qquad
    \\tilde{a}_{i,m} = a_{i,m} \\cdot \\sigma_{b,m}, \\qquad
    \\Delta \\tilde{b}_{i,m} = \\tilde{b}_{i,m} - \\frac{1}{M} \\sum_{k=1}^{M} \\tilde{b}_{i,k}

Supports both multi-model longitudinal pools (producing full cross-architecture Equated DIF
and optional family/paradigm aggregation) and single-group cross-sectional model zoos
(gracefully producing consensus item parameters without requiring >= 2 groups).

Compatible with Python >= 3.10.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from irtxai.core.cirt import CIRTResult


@dataclass
class EquatingResult:
    """Typed container returned by :func:`equate_item_banks`."""

    consensus_items: pd.DataFrame
    b_raw: pd.DataFrame
    b_equated: pd.DataFrame
    a_equated: pd.DataFrame
    c_floor: pd.DataFrame
    d_ceiling: pd.DataFrame
    equated_dif: pd.DataFrame
    family_dif: pd.DataFrame | None
    pairwise_rho: pd.DataFrame
    reliability_summary: dict[str, float]
    scale_params: pd.DataFrame

    @property
    def groups(self) -> list[str]:
        """Ordered list of equated model/group names."""
        return list(self.b_equated.columns)


def _resolve_id_column(df: pd.DataFrame, preferred: str = "item_id") -> str:
    """Locates the item identifier column across v0.2 (`item_id`) and legacy (`id`) tables."""
    if preferred in df.columns:
        return preferred
    for cand in ("item_id", "id"):
        if cand in df.columns:
            return cand
    raise KeyError(f"Could not find item ID column ('{preferred}', 'item_id', or 'id') in columns: {list(df.columns)}")


def _extract_param_series(df: pd.DataFrame, candidates: tuple[str, ...]) -> pd.Series:
    """Finds the first matching parameter column across v0.2 and legacy Paper 1 CSV schemas."""
    for col in candidates:
        if col in df.columns:
            return pd.to_numeric(df[col], errors="coerce")
    raise KeyError(f"None of expected parameter columns {candidates} found in {list(df.columns)}")


def equate_item_banks(
    item_banks: CIRTResult | dict[str, pd.DataFrame],
    *,
    eval_ids: list[str] | pd.Index | None = None,
    split_col: str | None = "split",
    eval_split: str | None = "test",
    id_col: str = "item_id",
    group_order: list[str] | None = None,
    group_to_family: dict[str, str] | None = None,
    family_order: list[str] | None = None,
) -> EquatingResult:
    """Performs exact Mean-Sigma scale equating and computes Equated DIF across item banks.

    Args:
        item_banks: Either a :class:`CIRTResult` from :class:`ContinuousIRT` or a mapping
            ``{group_name: item_params_df}`` containing columns ``(a, b, c, d)`` (or legacy
            ``CIRT_Discrimination_a``, ``CIRT_Logit_Difficulty_b``, etc.).
        eval_ids: Optional explicit ordered list of item IDs to equate on. If omitted,
            items are filtered by ``split_col == eval_split`` (when present) and intersected
            across all groups.
        split_col: Split column name used when ``eval_ids`` is ``None``.
        eval_split: Split value used to select unseen evaluation items (set to ``None`` to
            include all items).
        id_col: Preferred item identifier column name.
        group_order: Optional explicit ordering of model/group names.
        group_to_family: Optional mapping ``{group_name: family_name}`` to compute
            family-level mean Equated DIF (e.g., 31 YOLO models -> 6 families, or 25 GeoFMs
            -> ``EO-FM`` / ``Vision-FM`` / ``CNN``).
        family_order: Optional explicit ordering of family columns inside ``family_dif``.

    Returns:
        :class:`EquatingResult` containing consensus 4PL parameters, Mean-Sigma equated
        matrices, Equated DIF matrices, pairwise Spearman reliability, and scale parameters.
    """
    banks_raw = item_banks.item_params if isinstance(item_banks, CIRTResult) else item_banks
    if not banks_raw:
        raise ValueError("item_banks is empty; at least one group is required.")

    if group_order is not None:
        ordered_groups = [g for g in group_order if g in banks_raw]
        extras = [g for g in banks_raw.keys() if g not in ordered_groups]
        ordered_groups.extend(extras)
    else:
        ordered_groups = list(banks_raw.keys())

    # Align and optionally filter each bank to the unseen evaluation split
    indexed_banks: dict[str, pd.DataFrame] = {}
    for grp in ordered_groups:
        df_g = banks_raw[grp].copy()
        col_id = _resolve_id_column(df_g, preferred=id_col)
        df_g[col_id] = df_g[col_id].astype(str)

        if eval_ids is None and split_col is not None and eval_split is not None and split_col in df_g.columns:
            sp_mask = df_g[split_col].astype(str).str.strip().str.lower() == eval_split.strip().lower()
            if sp_mask.any():
                df_g = df_g.loc[sp_mask]

        indexed_banks[grp] = df_g.drop_duplicates(subset=[col_id]).set_index(col_id)

    # Determine common ordered evaluation item IDs
    if eval_ids is not None:
        common_ids = [str(i) for i in eval_ids]
        for grp, df_g in indexed_banks.items():
            common_ids = [i for i in common_ids if i in df_g.index]
    else:
        first_ids = list(indexed_banks[ordered_groups[0]].index)
        shared_set = set(first_ids)
        for grp in ordered_groups[1:]:
            shared_set &= set(indexed_banks[grp].index)
        common_ids = [i for i in first_ids if i in shared_set]

    if not common_ids:
        raise ValueError("Zero overlapping evaluation item IDs found across item banks.")

    # Assemble raw parameter matrices aligned to common_ids
    a_cols: dict[str, np.ndarray] = {}
    b_cols: dict[str, np.ndarray] = {}
    c_cols: dict[str, np.ndarray] = {}
    d_cols: dict[str, np.ndarray] = {}

    for grp in ordered_groups:
        aligned = indexed_banks[grp].reindex(common_ids)
        a_cols[grp] = _extract_param_series(aligned, ("a", "CIRT_Discrimination_a")).to_numpy(dtype=np.float64)
        b_cols[grp] = _extract_param_series(aligned, ("b", "CIRT_Logit_Difficulty_b")).to_numpy(dtype=np.float64)
        c_cols[grp] = _extract_param_series(aligned, ("c", "CIRT_Guessing_Floor_c")).to_numpy(dtype=np.float64)
        d_cols[grp] = _extract_param_series(aligned, ("d", "CIRT_Ceiling_d")).to_numpy(dtype=np.float64)

    a_raw_df = pd.DataFrame(a_cols, index=common_ids)
    b_raw_df = pd.DataFrame(b_cols, index=common_ids)
    c_df = pd.DataFrame(c_cols, index=common_ids)
    d_df = pd.DataFrame(d_cols, index=common_ids)

    a_raw_df.index.name = "item_id"
    b_raw_df.index.name = "item_id"
    c_df.index.name = "item_id"
    d_df.index.name = "item_id"

    # Mean-Sigma scale equating strictly on the evaluation split
    b_means = b_raw_df.mean(axis=0)
    b_stds = b_raw_df.std(axis=0, ddof=1).replace(0.0, np.nan).fillna(1.0)
    b_eq_df = (b_raw_df - b_means) / b_stds
    a_eq_df = a_raw_df.mul(b_stds, axis=1)

    consensus_b_eq = b_eq_df.mean(axis=1)
    equated_dif_df = b_eq_df.sub(consensus_b_eq, axis=0)

    # Optional family/paradigm DIF aggregation
    family_dif_df: pd.DataFrame | None = None
    if group_to_family is not None:
        fam_to_members: dict[str, list[str]] = {}
        for grp in ordered_groups:
            fam = group_to_family.get(grp)
            if fam is not None:
                fam_to_members.setdefault(str(fam), []).append(grp)
        if fam_to_members:
            if family_order is not None:
                fams_ordered = [f for f in family_order if f in fam_to_members]
                fams_ordered.extend(f for f in fam_to_members if f not in fams_ordered)
            else:
                fams_ordered = list(fam_to_members.keys())
            family_dif_df = pd.DataFrame(
                {fam: equated_dif_df[fam_to_members[fam]].mean(axis=1) for fam in fams_ordered},
                index=common_ids,
            )
            family_dif_df.index.name = "item_id"

    # Cross-model reliability (pairwise Spearman rho of item difficulty)
    if len(ordered_groups) >= 2:
        pairwise_rho = b_eq_df.corr(method="spearman")
        mat = pairwise_rho.to_numpy(dtype=np.float64)
        tri_u = mat[np.triu_indices_from(mat, k=1)]
        tri_u = tri_u[np.isfinite(tri_u)]
        reliability_summary: dict[str, float] = {
            "n_groups": float(len(ordered_groups)),
            "median_rho": float(np.median(tri_u)) if len(tri_u) > 0 else np.nan,
            "mean_rho": float(np.mean(tri_u)) if len(tri_u) > 0 else np.nan,
            "min_rho": float(np.min(tri_u)) if len(tri_u) > 0 else np.nan,
            "max_rho": float(np.max(tri_u)) if len(tri_u) > 0 else np.nan,
        }
    else:
        pairwise_rho = pd.DataFrame([[1.0]], index=ordered_groups, columns=ordered_groups)
        reliability_summary = {
            "n_groups": float(len(ordered_groups)),
            "median_rho": np.nan,
            "mean_rho": np.nan,
            "min_rho": np.nan,
            "max_rho": np.nan,
        }

    # Per-group scale & summary table
    scale_rows: list[dict[str, Any]] = []
    for grp in ordered_groups:
        scale_rows.append({
            "group": grp,
            "n_items": int(len(common_ids)),
            "b_mean": round(float(b_means[grp]), 4),
            "b_std": round(float(b_stds[grp]), 4),
            "b_p10": round(float(b_raw_df[grp].quantile(0.10)), 3),
            "b_median": round(float(b_raw_df[grp].median()), 3),
            "b_p90": round(float(b_raw_df[grp].quantile(0.90)), 3),
            "a_median": round(float(a_raw_df[grp].median()), 3),
            "c_mean": round(float(c_df[grp].mean()), 3),
            "d_median": round(float(d_df[grp].median()), 3),
        })
    scale_params_df = pd.DataFrame(scale_rows)

    # Consensus item table aligned to common_ids
    dif_std = b_eq_df.std(axis=1, ddof=1).to_numpy(dtype=np.float32) if len(ordered_groups) >= 2 else np.zeros(len(common_ids), dtype=np.float32)
    consensus_df = pd.DataFrame({
        "item_id": common_ids,
        "consensus_b_raw": b_raw_df.mean(axis=1).to_numpy(dtype=np.float32),
        "consensus_b_equated": consensus_b_eq.to_numpy(dtype=np.float32),
        "dif_b_std": dif_std,
        "consensus_a_equated": a_eq_df.mean(axis=1).to_numpy(dtype=np.float32),
        "consensus_c": c_df.mean(axis=1).to_numpy(dtype=np.float32),
        "consensus_d": d_df.mean(axis=1).to_numpy(dtype=np.float32),
    })

    return EquatingResult(
        consensus_items=consensus_df,
        b_raw=b_raw_df,
        b_equated=b_eq_df,
        a_equated=a_eq_df,
        c_floor=c_df,
        d_ceiling=d_df,
        equated_dif=equated_dif_df,
        family_dif=family_dif_df,
        pairwise_rho=pairwise_rho,
        reliability_summary=reliability_summary,
        scale_params=scale_params_df,
    )
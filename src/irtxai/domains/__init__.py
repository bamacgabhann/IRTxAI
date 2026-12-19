"""Built-in domain ``FeatureSchema`` plugins for ``irtxai``.

Importing ``irtxai.domains`` automatically registers all built-in SAR, optical RGB, and
multispectral Earth Observation schemas in :func:`irtxai.study.get_schema`.
"""

from __future__ import annotations

from irtxai.domains.multispectral import HLS_BURN_SCARS_SCHEMA, register_multispectral_schemas
from irtxai.domains.optical import (
    COCO_OBJECT_ZOO_SCHEMA,
    COCO_PERSON_SCHEMA,
    register_optical_schemas,
)
from irtxai.domains.sar import (
    OSSDD_DUAL_POL_SCHEMA,
    SAR_SINGLE_POL_SCHEMA,
    register_sar_schemas,
)

__all__ = [
    "SAR_SINGLE_POL_SCHEMA",
    "OSSDD_DUAL_POL_SCHEMA",
    "COCO_PERSON_SCHEMA",
    "COCO_OBJECT_ZOO_SCHEMA",
    "HLS_BURN_SCARS_SCHEMA",
    "register_sar_schemas",
    "register_optical_schemas",
    "register_multispectral_schemas",
]
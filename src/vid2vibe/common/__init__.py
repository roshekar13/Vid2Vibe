"""Shared contracts, configuration, and backend wrappers for all Vid2Vibe variants.

Importing this package does not import stable-audio-tools; backend modules are
loaded lazily (see :mod:`vid2vibe.common.upstream`).
"""

from . import contracts
from .config import (
    ConfigError,
    SharedBackendConfig,
    VariantConfig,
    assert_shared_backend_identical,
    load_all_variant_configs,
    load_variant_config,
)
from .contracts import (
    BackendUnavailableError,
    ClipFrameFeatures,
    ClipTokenSequence,
    ContractError,
    CropWindow,
    ForbiddenInputError,
    MissingArtifactError,
    ShapeError,
    TemporalConditioningInputs,
    TemporalTrack,
    TemporalTrackSpec,
    UnsupportedBackendFeatureError,
    Variant,
)

__all__ = [
    "BackendUnavailableError",
    "ClipFrameFeatures",
    "ClipTokenSequence",
    "ConfigError",
    "ContractError",
    "CropWindow",
    "ForbiddenInputError",
    "MissingArtifactError",
    "ShapeError",
    "SharedBackendConfig",
    "TemporalConditioningInputs",
    "TemporalTrack",
    "TemporalTrackSpec",
    "UnsupportedBackendFeatureError",
    "Variant",
    "VariantConfig",
    "assert_shared_backend_identical",
    "contracts",
    "load_all_variant_configs",
    "load_variant_config",
]

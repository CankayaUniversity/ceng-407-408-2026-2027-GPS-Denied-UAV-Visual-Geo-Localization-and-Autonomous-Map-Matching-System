"""Pluggable baselines: our pipeline and published competitors behind one interface."""

from uav_geoloc.baselines.base import (
    BaselineAdapter,
    BaselineMap,
    BaselinePrediction,
    BaselineQuery,
    BaselineSpec,
)
from uav_geoloc.baselines.catalog import default_registry
from uav_geoloc.baselines.registry import BaselineRegistry

__all__ = [
    "BaselineAdapter",
    "BaselineMap",
    "BaselinePrediction",
    "BaselineQuery",
    "BaselineRegistry",
    "BaselineSpec",
    "default_registry",
]

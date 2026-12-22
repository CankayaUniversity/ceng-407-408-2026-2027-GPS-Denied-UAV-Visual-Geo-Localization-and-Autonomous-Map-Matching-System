"""Built-in baselines and metadata slots for competitors from the literature review."""

from __future__ import annotations

from uav_geoloc.baselines.anyloc import ANYLOC_SPEC, AnyLocVladBaseline
from uav_geoloc.baselines.base import BaselineSpec
from uav_geoloc.baselines.classical import ORB_SPEC, SIFT_SPEC, ClassicalBaseline
from uav_geoloc.baselines.ours import OURS_SPEC, OursCascadedBaseline
from uav_geoloc.baselines.registry import BaselineRegistry
from uav_geoloc.baselines.stub import STUB_SPEC, StubBaseline
from uav_geoloc.baselines.wildnav import (
    WILDNAV_SIFT_SPEC,
    WILDNAV_SPEC,
    create_wildnav,
    create_wildnav_sift,
)

# Metadata only: an adapter can be attached later with BaselineRegistry.attach_factory.
COMPETITOR_SPECS: tuple[BaselineSpec, ...] = (
    BaselineSpec(
        id="xfeat_hierarchical",
        name="Hierarchical XFeat matching",
        citation="Zhang et al., 2025",
        family="coarse_to_fine",
        execution_tier="colab_heavy",
    ),
    BaselineSpec(
        id="ortholoc_adhop",
        name="OrthoLoC AdHoP",
        citation="Dhaouadi et al., NeurIPS 2025",
        family="coarse_to_fine",
        execution_tier="colab_heavy",
    ),
    BaselineSpec(
        id="anyvisloc_roma",
        name="AnyVisLoc with RoMa",
        citation="Ye et al., 2025",
        family="coarse_to_fine",
        execution_tier="colab_heavy",
        optional_packages=("romatch",),
    ),
    BaselineSpec(
        id="glvl",
        name="GLVL",
        citation="Li et al., 2023",
        family="coarse_to_fine",
        execution_tier="colab_heavy",
    ),
    BaselineSpec(
        id="os_fpi",
        name="OS-FPI",
        citation="Chen et al., 2024",
        family="direct_heatmap",
        execution_tier="colab_heavy",
        estimates_heading=False,
        estimates_altitude=False,
    ),
    BaselineSpec(
        id="sample4geo",
        name="Sample4Geo",
        citation="Deuser et al., 2023",
        family="retrieval_only",
        execution_tier="colab_heavy",
        estimates_heading=False,
        estimates_altitude=False,
    ),
    BaselineSpec(
        id="game4loc",
        name="Game4Loc",
        citation="Ji et al., 2025",
        family="retrieval_only",
        execution_tier="colab_heavy",
        estimates_heading=False,
        estimates_altitude=False,
    ),
    BaselineSpec(
        id="gim_dkm",
        name="GIM + DKM",
        citation="Shen et al., ICLR 2024",
        family="coarse_to_fine",
        execution_tier="colab_heavy",
    ),
)


def default_registry() -> BaselineRegistry:
    """Return a new registry with all built-in baselines and competitor slots."""
    registry = BaselineRegistry()
    registry.register(OURS_SPEC, OursCascadedBaseline)
    registry.register(SIFT_SPEC, lambda **kwargs: ClassicalBaseline("sift", **kwargs))
    registry.register(ORB_SPEC, lambda **kwargs: ClassicalBaseline("orb", **kwargs))
    registry.register(ANYLOC_SPEC, AnyLocVladBaseline)
    registry.register(STUB_SPEC, StubBaseline)
    registry.register(WILDNAV_SPEC, create_wildnav)
    registry.register(WILDNAV_SIFT_SPEC, create_wildnav_sift)
    for spec in COMPETITOR_SPECS:
        registry.register(spec)
    return registry

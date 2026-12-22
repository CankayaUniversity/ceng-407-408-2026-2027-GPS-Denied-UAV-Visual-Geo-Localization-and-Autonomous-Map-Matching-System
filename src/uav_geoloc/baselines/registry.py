"""Registry of baselines: metadata lookup, readiness probing and adapter creation."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

from uav_geoloc.baselines.base import FAMILIES, BaselineAdapter, BaselineSpec

Readiness = Literal["local_ready", "missing_deps", "colab_only"]
AdapterFactory = Callable[..., BaselineAdapter]


class BaselineRegistry:
    """Maps baseline ids to metadata and, where implemented, an adapter factory."""

    def __init__(self) -> None:
        self._specs: dict[str, BaselineSpec] = {}
        self._factories: dict[str, AdapterFactory] = {}

    def register(self, spec: BaselineSpec, factory: AdapterFactory | None = None) -> None:
        """Add a baseline. Without a factory it is a metadata-only slot (Colab tier only)."""
        if spec.id in self._specs:
            raise ValueError(f"Baseline {spec.id!r} is already registered")
        if factory is None and spec.execution_tier == "local":
            raise ValueError(f"Local baseline {spec.id!r} needs an adapter factory")
        self._specs[spec.id] = spec
        if factory is not None:
            self._factories[spec.id] = factory

    def attach_factory(self, baseline_id: str, factory: AdapterFactory) -> None:
        """Provide the adapter of a metadata-only slot."""
        spec = self.get(baseline_id)
        if spec.id in self._factories:
            raise ValueError(f"Baseline {spec.id!r} already has an adapter factory")
        self._factories[spec.id] = factory

    def get(self, baseline_id: str) -> BaselineSpec:
        """Return the metadata of ``baseline_id``."""
        if baseline_id not in self._specs:
            known = ", ".join(sorted(self._specs))
            raise KeyError(f"Unknown baseline {baseline_id!r}; registered: {known}")
        return self._specs[baseline_id]

    def has_adapter(self, baseline_id: str) -> bool:
        """Return whether code to run this baseline is registered."""
        return baseline_id in self._factories

    def specs(self) -> tuple[BaselineSpec, ...]:
        """Return all baselines in registration order."""
        return tuple(self._specs.values())

    def by_family(self) -> dict[str, tuple[BaselineSpec, ...]]:
        """Group baselines by family, leaving out empty families."""
        groups = {f: tuple(s for s in self.specs() if s.family == f) for f in FAMILIES}
        return {family: specs for family, specs in groups.items() if specs}

    def readiness(self, baseline_id: str) -> Readiness:
        """Report whether a baseline can run in this environment.

        A ``colab_heavy`` baseline is ``colab_only`` until it has an adapter and all its packages
        are installed, which is normally only the case on the Colab worker.
        """
        spec = self.get(baseline_id)
        runnable = (
            baseline_id in self._factories
            and not spec.missing_packages()
            and spec.has_required_dir()
        )
        if runnable:
            return "local_ready"
        return "colab_only" if spec.execution_tier == "colab_heavy" else "missing_deps"

    def create(self, baseline_id: str, **kwargs: Any) -> BaselineAdapter:
        """Create an adapter, passing ``kwargs`` to its factory."""
        spec = self.get(baseline_id)
        if baseline_id not in self._factories:
            raise RuntimeError(f"Baseline {baseline_id!r} has no adapter yet (catalog entry only)")
        missing = spec.missing_packages()
        if missing:
            raise RuntimeError(f"Baseline {baseline_id!r} needs: {', '.join(missing)}")
        return self._factories[baseline_id](**kwargs)

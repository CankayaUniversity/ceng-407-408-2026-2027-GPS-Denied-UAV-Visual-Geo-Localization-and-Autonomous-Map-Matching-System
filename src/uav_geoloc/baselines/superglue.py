"""SuperPoint + SuperGlue through Magic Leap's official code, configured as WildNav uses it.

The code and weights are licensed for academic or non-profit, noncommercial research only and may
not be redistributed, so they are never bundled or downloaded here. Accept the licence yourself,
check out the commit WildNav pins, and point ``UAV_GEOLOC_SUPERGLUE_DIR`` at it::

    git clone https://github.com/magicleap/SuperGluePretrainedNetwork
    git -C SuperGluePretrainedNetwork checkout ddcf11f42e7e0732a0c4607648f9448ea8d73590
"""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

from uav_geoloc.matching import LocalMatchResult

SUPERGLUE_DIR_ENV = "UAV_GEOLOC_SUPERGLUE_DIR"

# Values from src/superglue_utils.py in https://github.com/TIERS/wildnav.
WILDNAV_SUPERGLUE_CONFIG: dict[str, dict[str, Any]] = {
    "superpoint": {"nms_radius": 4, "keypoint_threshold": 0.01, "max_keypoints": -1},
    "superglue": {"weights": "outdoor", "sinkhorn_iterations": 20, "match_threshold": 0.5},
}


def _load_matching(checkout: Path) -> Any:
    """Import the official ``Matching`` network; its package is simply named ``models``."""
    if not (checkout / "models" / "matching.py").is_file():
        raise FileNotFoundError(f"No SuperGlue checkout at {checkout} (missing models/matching.py)")
    if "models" in sys.modules:
        origin = getattr(sys.modules["models"], "__file__", None)
        if origin is None or Path(origin).resolve().parent != (checkout / "models").resolve():
            raise ImportError("Another package named 'models' is already imported")
    sys.path.insert(0, str(checkout))
    try:
        return importlib.import_module("models.matching").Matching
    finally:
        sys.path.remove(str(checkout))


class SuperPointSuperGlueMatcher:
    """Official SuperGlue behind the ``LocalMatcher`` protocol. The network loads on first use."""

    def __init__(
        self,
        checkout: Path | str | None = None,
        *,
        device: str | None = None,
        network: Any | None = None,
    ) -> None:
        raw = checkout if checkout is not None else os.environ.get(SUPERGLUE_DIR_ENV)
        if raw is None and network is None:
            raise ValueError(
                f"WildNav needs the official SuperGlue code: set {SUPERGLUE_DIR_ENV} "
                "(see uav_geoloc/baselines/superglue.py)"
            )
        self._checkout = Path(raw) if raw is not None else None
        self._device = device
        self._network = network
        self._query: tuple[np.ndarray, dict[str, Any]] | None = None

    def _tensor(self, image: np.ndarray) -> Any:
        import cv2
        import torch

        gray = cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_RGB2GRAY)
        return torch.from_numpy(gray / 255.0).float()[None, None].to(self._device)

    def match(self, query_rgb: np.ndarray, tile_rgb: np.ndarray) -> LocalMatchResult:
        """Match two images; like WildNav, query features are computed once per query."""
        import torch

        if self._device is None:
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
        if self._network is None:
            assert self._checkout is not None
            matching = _load_matching(self._checkout)
            self._network = matching(WILDNAV_SUPERGLUE_CONFIG).eval().to(self._device)
        with torch.inference_mode():
            if self._query is None or self._query[0] is not query_rgb:
                tensor = self._tensor(query_rgb)
                features = self._network.superpoint({"image": tensor})
                data = {f"{key}0": features[key] for key in ("keypoints", "scores", "descriptors")}
                self._query = (query_rgb, {**data, "image0": tensor})
            data0 = self._query[1]
            pred = self._network({**data0, "image1": self._tensor(tile_rgb)})
        matches = pred["matches0"][0].cpu().numpy()
        valid = matches > -1
        return LocalMatchResult(
            data0["keypoints0"][0].cpu().numpy()[valid].astype(np.float64).reshape(-1, 2),
            pred["keypoints1"][0].cpu().numpy()[matches[valid]].astype(np.float64).reshape(-1, 2),
            pred["matching_scores0"][0].cpu().numpy()[valid].astype(np.float64),
        )

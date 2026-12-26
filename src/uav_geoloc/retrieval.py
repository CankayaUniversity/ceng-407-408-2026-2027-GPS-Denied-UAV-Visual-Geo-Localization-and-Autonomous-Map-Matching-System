"""Stage 2: query preprocessing, FAISS tile indexing, and expanding search radius R."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np

from uav_geoloc.features import l2_normalize
from uav_geoloc.synthetic import sample
from uav_geoloc.tiling import Tile, ground_footprint_m, tiles_touching_circle

DEFAULT_DESCRIPTOR_ORDER = ("cls", "gem", "vlad")


def expand_radius(
    base_radius_m: float,
    frames_since_fix: int,
    transmission_interval_s: float,
    max_speed_mps: float,
    *,
    max_radius_m: float | None = None,
) -> float:
    """Compute the expanding search radius ``R = R_0 + v_max * dt``.

    ``dt = frames_since_fix * transmission_interval_s``.
    If ``max_radius_m`` is provided, the returned radius is capped at that value.
    """
    if isinstance(frames_since_fix, bool) or frames_since_fix < 0:
        raise ValueError(f"frames_since_fix must be a non-negative integer, got {frames_since_fix}")
    if base_radius_m < 0:
        raise ValueError(f"base_radius_m must be non-negative, got {base_radius_m}")
    if transmission_interval_s < 0:
        raise ValueError(
            f"transmission_interval_s must be non-negative, got {transmission_interval_s}"
        )
    if max_speed_mps < 0:
        raise ValueError(f"max_speed_mps must be non-negative, got {max_speed_mps}")
    if max_radius_m is not None and max_radius_m < 0:
        raise ValueError(f"max_radius_m must be non-negative, got {max_radius_m}")

    dt = frames_since_fix * transmission_interval_s
    radius = float(base_radius_m + max_speed_mps * dt)
    if max_radius_m is not None:
        radius = min(radius, float(max_radius_m))
    return radius


def preprocess_query(
    frame: np.ndarray,
    heading_deg: float,
    *,
    altitude_m: float | None = None,
    fov_deg: float | None = None,
    tile_resolution_m: float | None = None,
    output_size: int | tuple[int, int] | None = None,
    fill: np.ndarray | float | None = None,
) -> np.ndarray:
    """North-align a nadir RGB frame and optionally scale it from barometric altitude.

    When ``altitude_m``, ``fov_deg``, and ``tile_resolution_m`` are all provided, the frame
    is rescaled by ``query_mpp / tile_resolution_m`` in the same single-pass bilinear warp
    as the north alignment. Unseen border pixels are filled with ``fill`` (defaults to the
    frame mean colour).
    """
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"frame must have shape (H, W, 3), got {frame.shape}")
    in_h, in_w = frame.shape[:2]
    if in_h <= 0 or in_w <= 0:
        raise ValueError(f"frame dimensions must be positive, got {(in_h, in_w)}")

    scale_args = (altitude_m, fov_deg, tile_resolution_m)
    if any(arg is not None for arg in scale_args) and not all(
        arg is not None for arg in scale_args
    ):
        raise ValueError(
            "altitude_m, fov_deg, and tile_resolution_m must either all be provided or all be None"
        )

    if altitude_m is not None and fov_deg is not None and tile_resolution_m is not None:
        if tile_resolution_m <= 0:
            raise ValueError(f"tile_resolution_m must be positive, got {tile_resolution_m}")
        query_mpp = ground_footprint_m(altitude_m, fov_deg) / in_w
        scale = query_mpp / tile_resolution_m
    else:
        scale = 1.0

    if output_size is None:
        if scale == 1.0:
            out_h, out_w = in_h, in_w
        else:
            out_h = max(1, round(in_h * scale))
            out_w = max(1, round(in_w * scale))
    elif isinstance(output_size, int):
        if output_size <= 0:
            raise ValueError(f"output_size must be positive, got {output_size}")
        out_h = out_w = output_size
    else:
        out_h, out_w = output_size
        if out_h <= 0 or out_w <= 0:
            raise ValueError(f"output_size dimensions must be positive, got {output_size}")

    axis_e = np.arange(out_w, dtype=np.float64) - (out_w - 1) / 2.0
    axis_n = -(np.arange(out_h, dtype=np.float64) - (out_h - 1) / 2.0)
    e, n = np.meshgrid(axis_e, axis_n)

    h_rad = math.radians(heading_deg)
    right = (e * math.cos(h_rad) - n * math.sin(h_rad)) / scale
    forward = (e * math.sin(h_rad) + n * math.cos(h_rad)) / scale

    cols = (in_w - 1) / 2.0 + right
    rows = (in_h - 1) / 2.0 - forward
    fill_val = frame.mean(axis=(0, 1)) if fill is None else fill
    return sample(frame, cols, rows, fill=fill_val)


@dataclass(frozen=True)
class RetrievalMatch:
    """Single candidate tile returned by FAISS retrieval."""

    tile_index: int
    tile: Tile
    score: float
    distance_m: float | None = None


def _prepare_vectors(
    vectors: np.ndarray, *, normalize: bool, expected_dim: int | None
) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"vectors must be a non-empty 2D array (N, D), got {arr.shape}")
    if expected_dim is not None and arr.shape[1] != expected_dim:
        raise ValueError(f"Expected descriptor dim {expected_dim}, got {arr.shape[1]}")
    if normalize:
        arr = l2_normalize(arr.astype(np.float64)).astype(np.float32)
    return np.ascontiguousarray(arr, dtype=np.float32)


def _tiles_from_arrays(archive: Mapping[str, np.ndarray]) -> tuple[Tile, ...]:
    """Rebuild tiles. Files written before ``tile_side_m`` was stored give a side of 0."""
    xy, pixel_window = archive["xy"], archive["pixel_window"]
    xy_arr = np.asarray(xy, dtype=np.float64)
    win_arr = np.asarray(pixel_window, dtype=np.int64)
    if xy_arr.ndim != 2 or xy_arr.shape[1] != 2:
        raise ValueError(f"xy must have shape (N, 2), got {xy_arr.shape}")
    if win_arr.shape != (xy_arr.shape[0], 3):
        raise ValueError(
            f"pixel_window must have shape ({xy_arr.shape[0]}, 3), got {win_arr.shape}"
        )
    sides = archive["tile_side_m"] if "tile_side_m" in archive else np.zeros(len(xy_arr))
    return tuple(
        Tile(int(col), int(row), int(size), float(x), float(y), float(side))
        for (col, row, size), (x, y), side in zip(win_arr, xy_arr, sides, strict=True)
    )


def _tile_metadata_arrays(tiles: Sequence[Tile]) -> dict[str, np.ndarray]:
    return {
        "xy": np.array([(t.x, t.y) for t in tiles], dtype=np.float64),
        "pixel_window": np.array([(t.col, t.row, t.size) for t in tiles], dtype=np.int64),
        "tile_side_m": np.array([t.side_m for t in tiles], dtype=np.float64),
    }


def _meta_sidecar_path(index_path: Path) -> Path:
    return Path(f"{index_path}.meta.npz")


class FaissTileIndex:
    """Inner-product FAISS index (``IndexFlatIP``) over tile descriptors with radius filtering."""

    def __init__(
        self,
        index: faiss.IndexFlatIP,
        tiles: Sequence[Tile],
        *,
        descriptor_name: str = "gem",
        normalize: bool = True,
    ) -> None:
        tile_tuple = tuple(tiles)
        if not tile_tuple:
            raise ValueError("tiles must be non-empty")
        if index.ntotal != len(tile_tuple):
            raise ValueError(
                f"FAISS index count ({index.ntotal}) does not match tiles ({len(tile_tuple)})"
            )
        self._index = index
        self.tiles: tuple[Tile, ...] = tile_tuple
        self.tile_xy = np.array([(t.x, t.y) for t in tile_tuple], dtype=np.float64)
        self.tile_sides_m = np.array([t.side_m for t in tile_tuple], dtype=np.float64)
        self.descriptor_name = descriptor_name
        self.normalize = normalize

    @property
    def ntotal(self) -> int:
        return int(self._index.ntotal)

    @property
    def dim(self) -> int:
        return int(self._index.d)

    @classmethod
    def build(
        cls,
        descriptors: np.ndarray,
        tiles: Sequence[Tile],
        *,
        descriptor_name: str = "gem",
        normalize: bool = True,
    ) -> FaissTileIndex:
        """Build an ``IndexFlatIP`` from tile descriptor vectors and matching tile metadata."""
        tile_tuple = tuple(tiles)
        if not tile_tuple:
            raise ValueError("tiles must be non-empty")
        mat = _prepare_vectors(descriptors, normalize=normalize, expected_dim=None)
        if mat.shape[0] != len(tile_tuple):
            raise ValueError(
                f"Descriptor count ({mat.shape[0]}) does not match tile count ({len(tile_tuple)})"
            )
        index = faiss.IndexFlatIP(mat.shape[1])
        index.add(mat)
        return cls(index, tile_tuple, descriptor_name=descriptor_name, normalize=normalize)

    def _matches_from_row(
        self,
        scores: np.ndarray,
        ids: np.ndarray,
        distances: np.ndarray | None,
    ) -> list[RetrievalMatch]:
        matches: list[RetrievalMatch] = []
        for score, idx_val in zip(scores, ids, strict=True):
            tile_idx = int(idx_val)
            if tile_idx < 0:
                continue
            dist = float(distances[tile_idx]) if distances is not None else None
            matches.append(
                RetrievalMatch(
                    tile_index=tile_idx,
                    tile=self.tiles[tile_idx],
                    score=float(score),
                    distance_m=dist,
                )
            )
        return matches

    def _search_single_prepared(
        self,
        query_vec: np.ndarray,
        *,
        k: int,
        prior_xy: tuple[float, float] | None,
        search_radius_m: float | None,
    ) -> list[RetrievalMatch]:
        distances: np.ndarray | None = None
        if prior_xy is not None:
            distances = np.hypot(self.tile_xy[:, 0] - prior_xy[0], self.tile_xy[:, 1] - prior_xy[1])

        if prior_xy is not None and search_radius_m is not None:
            assert distances is not None
            touching = tiles_touching_circle(
                self.tile_xy, self.tile_sides_m, prior_xy, search_radius_m
            )
            valid_ids = np.flatnonzero(touching).astype(np.int64)
            if len(valid_ids) == 0:
                return []
            effective_k = min(k, len(valid_ids))
            params = faiss.SearchParameters()
            params.sel = faiss.IDSelectorBatch(valid_ids)
            scores, ids = self._index.search(query_vec, effective_k, params=params)
        else:
            effective_k = min(k, self.ntotal)
            scores, ids = self._index.search(query_vec, effective_k)

        return self._matches_from_row(scores[0], ids[0], distances)

    def search(
        self,
        query: np.ndarray,
        *,
        k: int = 10,
        prior_xy: tuple[float, float] | None = None,
        search_radius_m: float | None = None,
    ) -> list[RetrievalMatch]:
        """Search top-``k`` tiles, optionally only those that touch the search circle.

        The circle has radius ``search_radius_m`` around ``prior_xy``.

        When ``prior_xy`` is ``None`` (or ``search_radius_m`` is ``None``), falls back to full-map
        search.
        """
        if k < 1:
            raise ValueError(f"k must be at least 1, got {k}")
        if search_radius_m is not None and search_radius_m < 0:
            raise ValueError(f"search_radius_m must be non-negative, got {search_radius_m}")
        q_mat = _prepare_vectors(query, normalize=self.normalize, expected_dim=self.dim)
        if q_mat.shape[0] != 1:
            raise ValueError(
                f"search expects a single query vector (D,) or (1, D), got {q_mat.shape}"
            )
        return self._search_single_prepared(
            q_mat, k=k, prior_xy=prior_xy, search_radius_m=search_radius_m
        )

    def search_batch(
        self,
        queries: np.ndarray,
        *,
        k: int = 10,
        priors_xy: Sequence[tuple[float, float] | None] | None = None,
        search_radii_m: Sequence[float | None] | float | None = None,
    ) -> list[list[RetrievalMatch]]:
        """Search top-``k`` tiles for a batch of query descriptors ``(Q, D)``."""
        if k < 1:
            raise ValueError(f"k must be at least 1, got {k}")
        q_mat = _prepare_vectors(queries, normalize=self.normalize, expected_dim=self.dim)
        n_queries = q_mat.shape[0]

        if priors_xy is None:
            prior_list: list[tuple[float, float] | None] = [None] * n_queries
        else:
            prior_list = list(priors_xy)
            if len(prior_list) != n_queries:
                raise ValueError(
                    f"priors_xy length ({len(prior_list)}) does not match queries ({n_queries})"
                )

        if search_radii_m is None or isinstance(search_radii_m, (int, float)):
            radius_val = float(search_radii_m) if search_radii_m is not None else None
            if radius_val is not None and radius_val < 0:
                raise ValueError(f"search_radii_m must be non-negative, got {radius_val}")
            radius_list: list[float | None] = [radius_val] * n_queries
        else:
            radius_list = list(search_radii_m)
            if len(radius_list) != n_queries:
                raise ValueError(
                    f"search_radii_m length ({len(radius_list)}) "
                    f"does not match queries ({n_queries})"
                )
            for r in radius_list:
                if r is not None and r < 0:
                    raise ValueError(f"search_radii_m values must be non-negative, got {r}")

        has_spatial_filter = any(
            prior is not None and radius is not None
            for prior, radius in zip(prior_list, radius_list, strict=True)
        )
        if not has_spatial_filter:
            effective_k = min(k, self.ntotal)
            scores, ids = self._index.search(q_mat, effective_k)
            results: list[list[RetrievalMatch]] = []
            for i in range(n_queries):
                prior = prior_list[i]
                distances = (
                    np.hypot(self.tile_xy[:, 0] - prior[0], self.tile_xy[:, 1] - prior[1])
                    if prior is not None
                    else None
                )
                results.append(self._matches_from_row(scores[i], ids[i], distances))
            return results

        return [
            self._search_single_prepared(
                q_mat[i : i + 1],
                k=k,
                prior_xy=prior_list[i],
                search_radius_m=radius_list[i],
            )
            for i in range(n_queries)
        ]

    def save(self, index_path: Path | str, *, write_metadata: bool = True) -> Path:
        """Persist the FAISS index (via ``serialize_index``) and optional sidecar metadata."""
        out_path = Path(index_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(faiss.serialize_index(self._index).tobytes())
        if write_metadata:
            np.savez_compressed(
                _meta_sidecar_path(out_path),
                descriptor_name=np.array(self.descriptor_name),
                normalize=np.array(self.normalize),
                **_tile_metadata_arrays(self.tiles),  # type: ignore[arg-type]
            )
        return out_path

    @classmethod
    def load(
        cls,
        index_path: Path | str,
        *,
        tiles: Sequence[Tile] | None = None,
        descriptor_name: str | None = None,
        normalize: bool | None = None,
    ) -> FaissTileIndex:
        """Reload a persisted ``FaissTileIndex`` from disk."""
        path = Path(index_path)
        if not path.is_file():
            raise FileNotFoundError(f"FAISS index file not found: {path}")
        raw_bytes = path.read_bytes()
        index = faiss.deserialize_index(np.frombuffer(raw_bytes, dtype=np.uint8))
        if not isinstance(index, faiss.IndexFlatIP):
            raise TypeError(f"Expected a FAISS IndexFlatIP in {path}, got {type(index).__name__}")

        if tiles is None or descriptor_name is None or normalize is None:
            meta_path = _meta_sidecar_path(path)
            if not meta_path.is_file():
                raise FileNotFoundError(
                    f"Metadata sidecar not found: {meta_path}. "
                    "Pass tiles, descriptor_name, and normalize explicitly."
                )
            with np.load(meta_path, allow_pickle=False) as meta:
                loaded_tiles = _tiles_from_arrays(meta)
                loaded_name = str(meta["descriptor_name"].item())
                loaded_norm = bool(meta["normalize"].item())
            tiles = loaded_tiles if tiles is None else tiles
            descriptor_name = loaded_name if descriptor_name is None else descriptor_name
            normalize = loaded_norm if normalize is None else normalize

        return cls(
            index,
            tiles,
            descriptor_name=descriptor_name,
            normalize=normalize,
        )


class TileRetriever:
    """Collection of per-descriptor ``FaissTileIndex`` instances sharing a common tile set."""

    def __init__(self, tiles: Sequence[Tile], indexes: Mapping[str, FaissTileIndex]) -> None:
        tile_tuple = tuple(tiles)
        if not tile_tuple:
            raise ValueError("tiles must be non-empty")
        if not indexes:
            raise ValueError("indexes must contain at least one descriptor")
        for name, idx in indexes.items():
            if idx.tiles != tile_tuple:
                raise ValueError(f"Index {name!r} tiles do not match TileRetriever tiles")
        self.tiles: tuple[Tile, ...] = tile_tuple
        self.indexes: dict[str, FaissTileIndex] = dict(indexes)

    @classmethod
    def from_descriptors(
        cls,
        descriptors: Mapping[str, np.ndarray],
        tiles: Sequence[Tile],
        *,
        normalize: bool = True,
    ) -> TileRetriever:
        """Build FAISS indexes for every descriptor matrix in ``descriptors``."""
        if not descriptors:
            raise ValueError("descriptors must contain at least one descriptor")
        indexes = {
            name: FaissTileIndex.build(mat, tiles, descriptor_name=name, normalize=normalize)
            for name, mat in descriptors.items()
        }
        return cls(tiles, indexes)

    @classmethod
    def from_npz(
        cls,
        features_path: Path | str,
        *,
        descriptors: Sequence[str] | None = None,
        normalize: bool = True,
    ) -> TileRetriever:
        """Build FAISS indexes from an ``.npz`` archive produced by ``extract_tile_features.py``."""
        path = Path(features_path)
        if not path.is_file():
            raise FileNotFoundError(f"Tile feature archive not found: {path}")
        with np.load(path, allow_pickle=False) as archive:
            tiles = _tiles_from_arrays(archive)
            if descriptors is None:
                keys = [k for k in DEFAULT_DESCRIPTOR_ORDER if k in archive.files]
            else:
                keys = list(descriptors)
                missing = [k for k in keys if k not in archive.files]
                if missing:
                    raise KeyError(f"Missing descriptor(s) {missing} in {path}")
            if not keys:
                raise ValueError(f"No descriptor arrays found in {path}")
            desc_map = {k: np.asarray(archive[k], dtype=np.float32) for k in keys}
        return cls.from_descriptors(desc_map, tiles, normalize=normalize)

    def get_index(self, descriptor: str) -> FaissTileIndex:
        """Return the ``FaissTileIndex`` for ``descriptor``."""
        if descriptor not in self.indexes:
            available = ", ".join(self.indexes)
            raise KeyError(f"Unknown descriptor {descriptor!r}; available: {available}")
        return self.indexes[descriptor]

    def search(
        self,
        descriptor: str,
        query: np.ndarray,
        *,
        k: int = 10,
        prior_xy: tuple[float, float] | None = None,
        search_radius_m: float | None = None,
    ) -> list[RetrievalMatch]:
        """Search top-``k`` tiles using the named descriptor index."""
        return self.get_index(descriptor).search(
            query, k=k, prior_xy=prior_xy, search_radius_m=search_radius_m
        )

    def search_batch(
        self,
        descriptor: str,
        queries: np.ndarray,
        *,
        k: int = 10,
        priors_xy: Sequence[tuple[float, float] | None] | None = None,
        search_radii_m: Sequence[float | None] | float | None = None,
    ) -> list[list[RetrievalMatch]]:
        """Batch-search top-``k`` tiles using the named descriptor index."""
        return self.get_index(descriptor).search_batch(
            queries, k=k, priors_xy=priors_xy, search_radii_m=search_radii_m
        )

    def save(self, directory: Path | str) -> Path:
        """Save all descriptor indexes (``<name>.faiss``) and shared ``metadata.npz``."""
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        names = list(self.indexes.keys())
        normalize_flags = [self.indexes[name].normalize for name in names]
        for name in names:
            self.indexes[name].save(out_dir / f"{name}.faiss", write_metadata=False)
        np.savez_compressed(
            out_dir / "metadata.npz",
            descriptors=np.array(names),
            normalize=np.array(normalize_flags, dtype=bool),
            **_tile_metadata_arrays(self.tiles),  # type: ignore[arg-type]
        )
        return out_dir

    @classmethod
    def load(
        cls,
        directory: Path | str,
        *,
        descriptors: Sequence[str] | None = None,
    ) -> TileRetriever:
        """Reload a ``TileRetriever`` saved with :meth:`save`."""
        in_dir = Path(directory)
        meta_path = in_dir / "metadata.npz"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Retriever metadata not found: {meta_path}")
        with np.load(meta_path, allow_pickle=False) as meta:
            tiles = _tiles_from_arrays(meta)
            stored_names = [str(name) for name in meta["descriptors"].tolist()]
            norm_arr = np.asarray(meta["normalize"], dtype=bool)
            norm_map = {name: bool(flag) for name, flag in zip(stored_names, norm_arr, strict=True)}

        selected = stored_names if descriptors is None else list(descriptors)
        missing = [name for name in selected if name not in norm_map]
        if missing:
            raise KeyError(f"Descriptor(s) {missing} not present in {in_dir}")

        indexes = {
            name: FaissTileIndex.load(
                in_dir / f"{name}.faiss",
                tiles=tiles,
                descriptor_name=name,
                normalize=norm_map[name],
            )
            for name in selected
        }
        return cls(tiles, indexes)


def compute_retrieval_recall(
    matches_per_query: Sequence[Sequence[RetrievalMatch]],
    truth_xy: np.ndarray,
    hit_radius_m: float,
    *,
    ks: Sequence[int] = (1, 5, 10),
) -> dict[int, float]:
    """Compute retrieval recall ``R@k`` for each ``k`` in ``ks``.

    A query counts as a hit at ``k`` if at least one of its top-``k`` matches lies within
    ``hit_radius_m`` (inclusive Euclidean distance) of ``truth_xy[i]``.
    """
    truth = np.asarray(truth_xy, dtype=np.float64)
    if truth.ndim != 2 or truth.shape[1] != 2:
        raise ValueError(f"truth_xy must have shape (N, 2), got {truth.shape}")
    if len(matches_per_query) != truth.shape[0]:
        raise ValueError(
            f"matches_per_query length ({len(matches_per_query)}) "
            f"does not match truth_xy ({truth.shape[0]})"
        )
    if truth.shape[0] == 0:
        raise ValueError("truth_xy must be non-empty")
    if hit_radius_m < 0:
        raise ValueError(f"hit_radius_m must be non-negative, got {hit_radius_m}")
    for k in ks:
        if k < 1:
            raise ValueError(f"Recall cutoff k must be >= 1, got {k}")

    n_queries = truth.shape[0]
    recall: dict[int, float] = {}
    for k in ks:
        hits = 0
        for i, matches in enumerate(matches_per_query):
            tx, ty = float(truth[i, 0]), float(truth[i, 1])
            if any(math.hypot(m.tile.x - tx, m.tile.y - ty) <= hit_radius_m for m in matches[:k]):
                hits += 1
        recall[k] = hits / n_queries
    return recall

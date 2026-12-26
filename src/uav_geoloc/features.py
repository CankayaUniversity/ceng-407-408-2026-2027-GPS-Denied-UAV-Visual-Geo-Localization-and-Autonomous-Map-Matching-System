"""DINOv2 global descriptors: CLS, GeM, and VLAD + PCA (AnyLoc-style)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
VALID_PRECISIONS = ("fp32", "bf16", "fp16")


def resolve_autocast_dtype(precision: str, device: str, torch_mod: Any) -> Any | None:
    """Resolve the CUDA autocast dtype for ``precision``, falling back to fp32 on non-CUDA."""
    if precision not in VALID_PRECISIONS:
        raise ValueError(f"precision must be one of {VALID_PRECISIONS}, got {precision!r}")
    if precision == "fp32" or not device.startswith("cuda"):
        return None
    return torch_mod.bfloat16 if precision == "bf16" else torch_mod.float16


def l2_normalize(x: np.ndarray) -> np.ndarray:
    """L2-normalize vectors along their last axis with numerical floor 1e-12."""
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def gem_pool(tokens: np.ndarray, p: int = 3) -> np.ndarray:
    """Generalized mean over the token axis of (batch, tokens, dim).

    ViT tokens can be negative, so p must be odd and the root keeps the sign.
    """
    if p < 1 or p % 2 == 0:
        raise ValueError("p must be a positive odd integer")
    mean = np.mean(tokens**p, axis=-2)
    return np.sign(mean) * np.abs(mean) ** (1 / p)


def _squared_distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise squared Euclidean distances between (M, C) and (K, C) in float64."""
    a_sq = np.sum(a * a, axis=1, keepdims=True)
    b_sq = np.sum(b * b, axis=1)[None, :]
    return np.maximum(a_sq + b_sq - 2.0 * (a @ b.T), 0.0)


def _svd_flip_rows(vt: np.ndarray) -> np.ndarray:
    """Make right-singular vector signs deterministic across platforms and BLAS backends."""
    max_cols = np.argmax(np.abs(vt), axis=1)
    signs = np.where(vt[np.arange(vt.shape[0]), max_cols] < 0.0, -1.0, 1.0)
    return vt * signs[:, None]


def fit_kmeans(
    descriptors: np.ndarray,
    num_clusters: int = 32,
    *,
    max_iter: int = 100,
    tol: float = 1e-4,
    max_samples: int = 50_000,
    seed: int = 0,
) -> np.ndarray:
    """Fit a deterministic k-means vocabulary on 2D patch descriptors (M, dim)."""
    if descriptors.ndim != 2:
        raise ValueError(f"descriptors must be 2D (M, dim), got shape {descriptors.shape}")
    if num_clusters < 1:
        raise ValueError(f"num_clusters must be >= 1, got {num_clusters}")
    if descriptors.shape[0] < num_clusters:
        raise ValueError(
            f"Need at least num_clusters ({num_clusters}) descriptors, got {descriptors.shape[0]}"
        )

    rng = np.random.default_rng(seed)
    samples = np.asarray(descriptors, dtype=np.float64)
    cap = max(max_samples, num_clusters)
    if samples.shape[0] > cap:
        idx = rng.choice(samples.shape[0], size=cap, replace=False)
        samples = samples[idx]

    n_samples, dim = samples.shape
    centroids = np.empty((num_clusters, dim), dtype=np.float64)

    # k-means++ initialization
    first = int(rng.integers(0, n_samples))
    centroids[0] = samples[first]
    min_sq_dist = _squared_distances(samples, centroids[:1])[:, 0]

    for k in range(1, num_clusters):
        total = float(min_sq_dist.sum())
        if total <= 1e-12:
            choice = int(rng.integers(0, n_samples))
        else:
            probs = min_sq_dist / total
            choice = int(rng.choice(n_samples, p=probs))
        centroids[k] = samples[choice]
        new_sq = _squared_distances(samples, centroids[k : k + 1])[:, 0]
        min_sq_dist = np.minimum(min_sq_dist, new_sq)

    # Lloyd's iterations
    for _ in range(max_iter):
        sq_dists = _squared_distances(samples, centroids)
        labels = np.argmin(sq_dists, axis=1)
        assigned_dists = sq_dists[np.arange(n_samples), labels].copy()

        new_centroids = np.empty_like(centroids)
        for k in range(num_clusters):
            mask = labels == k
            if np.any(mask):
                new_centroids[k] = samples[mask].mean(axis=0)
            else:
                farthest = int(np.argmax(assigned_dists))
                new_centroids[k] = samples[farthest]
                assigned_dists[farthest] = -1.0

        shift = float(np.linalg.norm(new_centroids - centroids, axis=1).max())
        centroids = new_centroids
        if shift <= tol:
            break

    return centroids.astype(np.float32 if descriptors.dtype == np.float32 else np.float64)


def vlad_encode(
    patches: np.ndarray,
    centroids: np.ndarray,
    *,
    chunk_size: int = 256,
) -> np.ndarray:
    """Encode patch features (N, patches, dim) into intra- and L2-normalized VLAD (N, K*dim)."""
    if patches.ndim != 3:
        raise ValueError(f"patches must have shape (N, patches, dim), got {patches.shape}")
    if centroids.ndim != 2:
        raise ValueError(f"centroids must have shape (K, dim), got {centroids.shape}")
    if patches.shape[0] < 1 or patches.shape[1] < 1:
        raise ValueError(f"patches must have N >= 1 and patches >= 1, got {patches.shape}")
    if patches.shape[2] != centroids.shape[1]:
        raise ValueError(f"Patch dim ({patches.shape[2]}) != centroid dim ({centroids.shape[1]})")

    out_dtype = np.float32 if patches.dtype == np.float32 else np.float64
    c64 = np.asarray(centroids, dtype=np.float64)
    n_samples, n_patches, dim = patches.shape
    num_clusters = c64.shape[0]
    cluster_ids = np.arange(num_clusters)

    encoded_chunks: list[np.ndarray] = []
    for start in range(0, n_samples, chunk_size):
        sub = l2_normalize(np.asarray(patches[start : start + chunk_size], dtype=np.float64))
        b = sub.shape[0]
        flat = sub.reshape(b * n_patches, dim)
        assign = np.argmin(_squared_distances(flat, c64), axis=1).reshape(b, n_patches)

        # Indicator matrix (B, K, P): sum_{p in k} (x_p - c_k) = (I @ X) - count_k * c_k
        indicators = (assign[:, None, :] == cluster_ids[None, :, None]).astype(np.float64)
        patch_sums = indicators @ sub  # (B, K, C)
        counts = indicators.sum(axis=2, keepdims=True)  # (B, K, 1)
        residuals = patch_sums - counts * c64[None, :, :]

        # Intra-normalization per cluster followed by global L2-normalization.
        intra = l2_normalize(residuals).reshape(b, num_clusters * dim)
        encoded_chunks.append(l2_normalize(intra))

    result = np.concatenate(encoded_chunks, axis=0)
    return result.astype(out_dtype, copy=False)


@dataclass(frozen=True)
class VladPCA:
    """Fitted k-means VLAD vocabulary and PCA projection producing L2-normalized (N, D) vectors."""

    centroids: np.ndarray
    pca_mean: np.ndarray
    pca_components: np.ndarray
    whiten_scale: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.centroids.ndim != 2:
            raise ValueError("centroids must be 2D (K, dim)")
        vlad_dim = self.centroids.shape[0] * self.centroids.shape[1]
        if self.pca_mean.shape != (vlad_dim,):
            raise ValueError(f"pca_mean must have shape ({vlad_dim},), got {self.pca_mean.shape}")
        if self.pca_components.ndim != 2 or self.pca_components.shape[1] != vlad_dim:
            raise ValueError(
                f"pca_components must have shape (D, {vlad_dim}), got {self.pca_components.shape}"
            )
        if self.pca_components.shape[0] < 1:
            raise ValueError("pca_components must have D >= 1")
        if self.whiten_scale is not None and self.whiten_scale.shape != (
            self.pca_components.shape[0],
        ):
            raise ValueError("whiten_scale length must match D")

    @property
    def num_clusters(self) -> int:
        return int(self.centroids.shape[0])

    @property
    def patch_dim(self) -> int:
        return int(self.centroids.shape[1])

    @property
    def vlad_dim(self) -> int:
        return self.num_clusters * self.patch_dim

    @property
    def out_dim(self) -> int:
        return int(self.pca_components.shape[0])

    @classmethod
    def fit(
        cls,
        patches: np.ndarray,
        *,
        num_clusters: int = 32,
        out_dim: int = 256,
        whiten: bool = False,
        max_iter: int = 100,
        max_kmeans_samples: int = 50_000,
        seed: int = 0,
    ) -> VladPCA:
        """Fit k-means vocabulary and PCA projection once on development patch features."""
        if patches.ndim != 3:
            raise ValueError(f"patches must have shape (N, patches, dim), got {patches.shape}")
        n_samples, n_patches, dim = patches.shape
        if num_clusters < 1:
            raise ValueError(f"num_clusters must be >= 1, got {num_clusters}")
        vlad_dim = num_clusters * dim
        if out_dim < 1 or out_dim > vlad_dim:
            raise ValueError(f"out_dim must be in [1, {vlad_dim}], got {out_dim}")

        norm_patches = l2_normalize(np.asarray(patches, dtype=np.float64))
        flat_tokens = norm_patches.reshape(n_samples * n_patches, dim)
        centroids = fit_kmeans(
            flat_tokens,
            num_clusters=num_clusters,
            max_iter=max_iter,
            max_samples=max_kmeans_samples,
            seed=seed,
        )

        vlad_vecs = vlad_encode(norm_patches, centroids)
        pca_mean = vlad_vecs.mean(axis=0)
        centered = vlad_vecs - pca_mean

        _u, singular_vals, vt = np.linalg.svd(centered, full_matrices=False)
        vt = _svd_flip_rows(vt)

        rank = min(vt.shape[0], out_dim)
        components = np.zeros((out_dim, vlad_dim), dtype=np.float64)
        components[:rank] = vt[:rank]

        whiten_scale: np.ndarray | None = None
        if whiten:
            denom = float(max(n_samples - 1, 1))
            variances = (singular_vals[:rank] ** 2) / denom
            scale = np.zeros(out_dim, dtype=np.float64)
            valid = variances > 1e-12
            scale[:rank] = np.where(valid, 1.0 / np.sqrt(np.maximum(variances, 1e-12)), 0.0)
            whiten_scale = scale

        return cls(
            centroids=centroids,
            pca_mean=pca_mean,
            pca_components=components,
            whiten_scale=whiten_scale,
        )

    def with_out_dim(self, out_dim: int) -> VladPCA:
        """Return a view of this model truncated to the top ``out_dim`` PCA components."""
        if out_dim < 1 or out_dim > self.out_dim:
            raise ValueError(f"out_dim must be in [1, {self.out_dim}], got {out_dim}")
        return VladPCA(
            centroids=self.centroids,
            pca_mean=self.pca_mean,
            pca_components=self.pca_components[:out_dim].copy(),
            whiten_scale=(
                self.whiten_scale[:out_dim].copy() if self.whiten_scale is not None else None
            ),
        )

    def transform(self, patches: np.ndarray) -> np.ndarray:
        """Encode patch features (N, patches, dim) into L2-normalized (N, D) descriptors."""
        out_dtype = np.float32 if patches.dtype == np.float32 else np.float64
        vlad_vecs = vlad_encode(np.asarray(patches, dtype=np.float64), self.centroids)
        projected = (vlad_vecs - self.pca_mean) @ self.pca_components.T
        if self.whiten_scale is not None:
            projected = projected * self.whiten_scale[None, :]
        normed = l2_normalize(projected)
        return normed.astype(out_dtype, copy=False)

    def __call__(self, patches: np.ndarray) -> np.ndarray:
        return self.transform(patches)

    def save(self, path: Path | str) -> Path:
        """Save fitted centroids and PCA parameters to a compressed .npz archive."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        has_whiten = self.whiten_scale is not None
        whiten_arr = (
            self.whiten_scale if self.whiten_scale is not None else np.empty(0, dtype=np.float64)
        )
        np.savez_compressed(
            out_path,
            centroids=self.centroids,
            pca_mean=self.pca_mean,
            pca_components=self.pca_components,
            has_whiten=np.array(has_whiten),
            whiten_scale=whiten_arr,
        )
        return out_path

    @classmethod
    def load(cls, path: Path | str) -> VladPCA:
        """Reload a saved VladPCA vocabulary and PCA model from an .npz archive."""
        with np.load(Path(path), allow_pickle=False) as archive:
            centroids = np.asarray(archive["centroids"], dtype=np.float64)
            pca_mean = np.asarray(archive["pca_mean"], dtype=np.float64)
            pca_components = np.asarray(archive["pca_components"], dtype=np.float64)
            has_whiten = bool(archive["has_whiten"].item())
            whiten_scale = (
                np.asarray(archive["whiten_scale"], dtype=np.float64) if has_whiten else None
            )
        return cls(
            centroids=centroids,
            pca_mean=pca_mean,
            pca_components=pca_components,
            whiten_scale=whiten_scale,
        )


class DinoV2Extractor:
    """DINOv2 feature extractor producing L2-normalized CLS, GeM, and optional VLAD+PCA vectors."""

    def __init__(
        self,
        model_name: str = "dinov2_vits14",
        image_size: int = 224,
        device: str | None = None,
        vlad: VladPCA | Path | str | None = None,
        backbone: Any | None = None,
        precision: str = "fp32",
    ) -> None:
        import torch

        if image_size % 14:
            raise ValueError("image_size must be a multiple of 14")
        if precision not in VALID_PRECISIONS:
            raise ValueError(f"precision must be one of {VALID_PRECISIONS}, got {precision!r}")
        self.torch = torch
        self.image_size = image_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.precision = precision
        self._autocast_dtype = resolve_autocast_dtype(precision, self.device, torch)
        self.effective_precision = precision if self._autocast_dtype is not None else "fp32"
        if backbone is not None:
            self.model = backbone.eval().to(self.device)
        else:
            # Downloads code and weights on first use.
            loaded = torch.hub.load("facebookresearch/dinov2", model_name)
            self.model = loaded.eval().to(self.device)

        if isinstance(vlad, (Path, str)):
            self.vlad: VladPCA | None = VladPCA.load(vlad)
        else:
            self.vlad = vlad

    def forward_tokens(self, images: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """Run backbone forward pass and return raw (cls_tokens, patch_tokens) float32 arrays."""
        if not images:
            raise ValueError("images must be non-empty")
        torch = self.torch
        mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
        resized = []
        for image in images:
            t = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1)[None]
            resized.append(
                torch.nn.functional.interpolate(
                    t.float() / 255,
                    size=(self.image_size, self.image_size),
                    mode="bilinear",
                    align_corners=False,
                    antialias=True,
                )
            )
        batch = ((torch.cat(resized) - mean) / std).to(self.device)
        with torch.inference_mode():
            if self._autocast_dtype is not None:
                with torch.amp.autocast(device_type="cuda", dtype=self._autocast_dtype):
                    out = self.model.forward_features(batch)
            else:
                out = self.model.forward_features(batch)
        cls = out["x_norm_clstoken"].float().cpu().numpy()
        patches = out["x_norm_patchtokens"].float().cpu().numpy()
        return cls, patches

    def forward_all_tokens(
        self, images: list[np.ndarray], *, batch_size: int = 16
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run ``forward_tokens`` in batches and join the results."""
        batches = [
            self.forward_tokens(images[i : i + batch_size])
            for i in range(0, len(images), batch_size)
        ]
        return (
            np.concatenate([cls for cls, _ in batches], axis=0),
            np.concatenate([patches for _, patches in batches], axis=0),
        )

    def fit_vlad(
        self,
        images: list[np.ndarray],
        *,
        num_clusters: int = 32,
        out_dim: int = 256,
        whiten: bool = False,
        batch_size: int = 16,
        seed: int = 0,
        patches: np.ndarray | None = None,
    ) -> VladPCA:
        """Fit VLAD+PCA on development images, attach it to this extractor, and return it.

        ``patches`` are the images' patch tokens, if they were already computed.
        """
        if patches is None:
            patches = self.forward_all_tokens(images, batch_size=batch_size)[1]
        self.vlad = VladPCA.fit(
            patches,
            num_clusters=num_clusters,
            out_dim=out_dim,
            whiten=whiten,
            seed=seed,
        )
        return self.vlad

    def __call__(self, images: list[np.ndarray]) -> dict[str, np.ndarray]:
        """images: HxWx3 uint8 arrays. Returns L2-normalized 'cls', 'gem', and optional 'vlad'."""
        return self.describe_tokens(*self.forward_tokens(images))

    def describe_tokens(self, cls: np.ndarray, patches: np.ndarray) -> dict[str, np.ndarray]:
        """Turn the output of ``forward_tokens`` into the descriptors of ``__call__``."""
        out: dict[str, np.ndarray] = {
            "cls": l2_normalize(cls),
            "gem": l2_normalize(gem_pool(patches)),
        }
        if self.vlad is not None:
            out["vlad"] = self.vlad(patches)
        return out

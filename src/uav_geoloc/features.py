"""DINOv2 global descriptors (CLS and GeM). VLAD is added in WP2."""

from __future__ import annotations

import numpy as np

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def l2_normalize(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def gem_pool(tokens: np.ndarray, p: int = 3) -> np.ndarray:
    """Generalized mean over the token axis of (batch, tokens, dim).

    ViT tokens can be negative, so p must be odd and the root keeps the sign.
    """
    if p < 1 or p % 2 == 0:
        raise ValueError("p must be a positive odd integer")
    mean = np.mean(tokens**p, axis=-2)
    return np.sign(mean) * np.abs(mean) ** (1 / p)


class DinoV2Extractor:
    def __init__(
        self, model_name: str = "dinov2_vits14", image_size: int = 224, device: str | None = None
    ):
        import torch

        if image_size % 14:
            raise ValueError("image_size must be a multiple of 14")
        self.torch = torch
        self.image_size = image_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # Downloads code and weights on first use.
        model = torch.hub.load("facebookresearch/dinov2", model_name)
        self.model = model.eval().to(self.device)

    def __call__(self, images: list[np.ndarray]) -> dict[str, np.ndarray]:
        """images: HxWx3 uint8 arrays. Returns L2-normalized 'cls' and 'gem'."""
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
            out = self.model.forward_features(batch)
        cls = out["x_norm_clstoken"].cpu().numpy()
        patches = out["x_norm_patchtokens"].cpu().numpy()
        return {"cls": l2_normalize(cls), "gem": l2_normalize(gem_pool(patches))}

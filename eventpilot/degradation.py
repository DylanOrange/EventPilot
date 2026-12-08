"""RGB degradations (low light, overexposure, motion blur) for training and the Degraded test parts."""

from __future__ import annotations

import math
import random
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

KINDS = ("low_light", "overexpose", "motion_blur")
GAMMA = 2.2

# Fixed test strengths, mild -> severe (levels 2 and 3 are at the ends of the training range).
LEVELS = {
    "low_light": {"gain": (0.2, 0.05, 0.01)},        # about -2.3 / -4.3 / -6.6 EV
    "overexpose": {"gain": (4.0, 30.0, 150.0)},      # about +2.0 / +4.9 / +7.2 EV
    "motion_blur": {"length_frac": (0.01, 0.03, 0.08)},
}


def draw(kind: str, rng: random.Random) -> dict[str, Any]:
    """Parameters of one degradation; ``kind="mixed"`` picks one of the three kinds first."""
    if kind == "mixed":
        kind = rng.choice(KINDS)
    if kind == "low_light":  # linear-domain gain plus shot and read noise, then 8-bit quantisation
        return {"kind": kind, "gain": rng.uniform(0.005, 0.05), "photons": rng.uniform(150.0, 600.0),
                "read_noise": rng.uniform(0.002, 0.01), "noise_seed": rng.randrange(2**31)}
    if kind == "overexpose":
        return {"kind": kind, "gain": rng.uniform(30.0, 150.0)}
    if kind == "motion_blur":
        return {"kind": kind, "length_frac": rng.uniform(0.03, 0.08), "angle": rng.uniform(0.0, math.pi)}
    raise ValueError(f"unknown degradation {kind!r}")


def train_params(rng: random.Random) -> dict[str, Any]:
    """One degradation of a random kind, strength from the training range."""
    return draw("mixed", rng)


def test_params(spec: dict[str, Any] | None) -> dict[str, Any] | None:
    """The degradation of a test question; a ``level`` fixes the strength (noise and blur direction stay drawn)."""
    if spec is None:
        return None
    kind, level = spec["kind"], spec.get("level")
    params = draw(kind, random.Random(int(spec["seed"])))
    if level is None:
        return params
    params.update({name: values[level - 1] for name, values in LEVELS[kind].items()})
    params["level"] = level
    return params


def _line_kernel(length: int, angle: float) -> torch.Tensor:
    size = length if length % 2 else length + 1
    kernel = torch.zeros(size, size)
    center = (size - 1) / 2
    for t in torch.linspace(-(length - 1) / 2, (length - 1) / 2, steps=4 * length):
        kernel[round(center + float(t) * math.sin(angle)), round(center + float(t) * math.cos(angle))] = 1.0
    return kernel / kernel.sum()


def _degrade_tensor(x: torch.Tensor, params: dict[str, Any]) -> torch.Tensor:
    """``[3, H, W]`` RGB in [0, 1]."""
    x = x[None].float()
    kind = params["kind"]
    if kind == "low_light":
        generator = torch.Generator().manual_seed(params["noise_seed"])
        linear = x.clamp(0, 1).pow(GAMMA) * params["gain"]
        noise_std = (linear / params["photons"] + params["read_noise"] ** 2).sqrt()
        noise = torch.randn(x.shape, generator=generator).to(x.device)
        linear = (linear + noise * noise_std).clamp(0, 1)
        x = torch.round(linear.pow(1 / GAMMA) * 255) / 255
    elif kind == "overexpose":
        x = (x.clamp(0, 1).pow(GAMMA) * params["gain"]).clamp(0, 1).pow(1 / GAMMA)
    elif kind == "motion_blur":
        length = max(3, round(params["length_frac"] * x.shape[-1]))
        kernel = _line_kernel(length, params["angle"]).to(device=x.device, dtype=x.dtype)
        pad = kernel.shape[-1] // 2
        x = F.conv2d(F.pad(x, (pad, pad, pad, pad), mode="replicate"), kernel.expand(3, 1, *kernel.shape), groups=3)
    else:
        raise ValueError(f"unknown degradation {kind!r}")
    return x[0]


def apply(image: Image.Image, params: dict[str, Any] | None, device: torch.device | str = "cpu") -> Image.Image:
    if params is None:
        return image
    x = torch.from_numpy(np.asarray(image.convert("RGB"), dtype=np.float32).copy()).permute(2, 0, 1) / 255.0
    out = _degrade_tensor(x.to(device), params).cpu()
    return Image.fromarray((out.permute(1, 2, 0).numpy() * 255).round().clip(0, 255).astype(np.uint8))

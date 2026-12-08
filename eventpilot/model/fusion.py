"""Event fusion: local injection into the current frame's visual tokens and one step token per 50 ms."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from eventpilot.events import INPUT_HW, STEPS_PER_WINDOW

STAGE3_DIM, STAGE4_DIM = 256, 512
LOCAL_SAMPLES = 5  # stage-3 time steps sampled for the local injection


def sampled_steps(num_steps: int) -> tuple[int, ...]:
    """Five equally spaced steps ending at the last one: (1, 3, 5, 7, 9) for a 0.5 s window of ten steps."""
    return tuple(max(0, (i + 1) * num_steps // LOCAL_SAMPLES - 1) for i in range(LOCAL_SAMPLES))


def _to_grid(points: Tensor) -> Tensor:
    """Event-input pixels (x, y) -> grid_sample coordinates [1, 1, N, 2]."""
    h, w = INPUT_HW
    return torch.stack([points[:, 0] / w * 2 - 1, points[:, 1] / h * 2 - 1], dim=-1).float().view(1, 1, -1, 2)


class EventFusion(nn.Module):
    def __init__(self, hidden_size: int, mid_dim: int = 2048) -> None:
        super().__init__()
        in_dim = STAGE3_DIM * LOCAL_SAMPLES + STAGE4_DIM
        self.local = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, mid_dim), nn.GELU(),
                                   nn.Linear(mid_dim, hidden_size))
        self.local_gate = nn.Parameter(torch.zeros(()))
        self.global_in = nn.Sequential(nn.LayerNorm(STAGE4_DIM), nn.Linear(STAGE4_DIM, mid_dim), nn.GELU(),
                                       nn.LayerNorm(mid_dim), nn.Linear(mid_dim, hidden_size))
        nn.init.zeros_(self.global_in[-1].weight)
        nn.init.zeros_(self.global_in[-1].bias)
        self.step_position = nn.Parameter(torch.randn(STEPS_PER_WINDOW, mid_dim) * 0.02)

    def forward(self, steps: list[dict[int, Tensor]], points: Tensor) -> tuple[Tensor, Tensor]:
        """RVT outputs and token positions -> local term [N, hidden] and step tokens [1, steps, hidden]."""
        grid = _to_grid(points)
        maps = [steps[s][3] for s in sampled_steps(len(steps))] + [steps[-1][4]]
        features = torch.cat([nn.functional.grid_sample(m.float(), grid, mode="bilinear", align_corners=False)[0, :, 0].t()
                              for m in maps], dim=1)
        local = self.local(features.to(self.local[1].weight.dtype))
        inside = (grid[0, 0].abs() <= 1).all(dim=-1).to(local.dtype)[:, None]
        local = self._center_normalise(local, inside) * inside

        pooled = torch.stack([s[4].float().mean(dim=(2, 3))[0] for s in steps])
        position = self.step_position
        if len(steps) != STEPS_PER_WINDOW:  # longer windows (2 s map questions) interpolate the learned positions
            position = nn.functional.interpolate(position.t()[None], size=len(steps), mode="linear",
                                                 align_corners=False)[0].t()
        h = self.global_in[:3](pooled.to(self.global_in[1].weight.dtype)) + position
        return local, self.global_in[3:](h)[None]

    @staticmethod
    def _center_normalise(local: Tensor, inside: Tensor) -> Tensor:
        """Center each token's term over the in-field tokens and normalise it to unit RMS."""
        if int((inside[:, 0] > 0).sum()) < 2:
            return torch.zeros_like(local)
        centred = local - (local * inside).sum(0, keepdim=True) / inside.sum()
        return nn.functional.layer_norm(centred.float(), centred.shape[-1:]).to(local.dtype)

    def inject(self, visual: Tensor, local: Tensor) -> Tensor:
        """Add the local term to the current frame's visual tokens, scaled by tanh(gate) x each token's RMS."""
        scale = visual.float().pow(2).mean(dim=-1, keepdim=True).sqrt() * torch.tanh(self.local_gate.float())
        return visual + (scale * local.float()).to(visual.dtype)

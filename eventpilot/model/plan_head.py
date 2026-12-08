"""Plan head of the planner: regresses the six waypoints and the ego state from the last prompt token."""

from __future__ import annotations

import json
import math
from typing import Any

from torch import Tensor, nn

WAYPOINTS = 6
TRAJ_SCALE = 10.0           # m
EGO_SCALE = (10.0, 10.0)    # speed m/s, yaw rate deg/s
BETA = 0.05                 # smooth L1 transition in scaled units


class PlanHead(nn.Module):
    def __init__(self, hidden_size: int, dim: int = 1024) -> None:
        super().__init__()
        self.mlp = nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, dim), nn.GELU(),
                                 nn.Linear(dim, 2 * WAYPOINTS + 2))

    def forward(self, hidden: Tensor) -> tuple[Tensor, Tensor]:
        """[B, hidden] -> waypoints [B, 6, 2] (m) and ego state [B, 2] (speed m/s, yaw rate deg/s)."""
        out = self.mlp(hidden.to(self.mlp[1].weight.dtype)).float()
        return out[:, :2 * WAYPOINTS].reshape(-1, WAYPOINTS, 2) * TRAJ_SCALE, out[:, 2 * WAYPOINTS:] * out.new_tensor(EGO_SCALE)


def targets(row: dict[str, Any]) -> dict[str, list]:
    """Regression targets of a row: ``traj`` (E1) and ``ego`` (E1, E2), when labelled."""
    out: dict[str, list] = {}
    if row["task"] == "E1":
        points = json.loads(row["answer"])
        if len(points) == WAYPOINTS and all(math.isfinite(v) for p in points for v in p):
            out["traj"] = points
    ego = row.get("evidence", {}).get("ego_state") or {}
    pair = [ego.get("speed_mps"), ego.get("yaw_rate_dps")]
    if row["task"] in ("E1", "E2") and all(isinstance(v, (int, float)) and math.isfinite(v) for v in pair):
        out["ego"] = [float(v) for v in pair]
    return out


def losses(traj: Tensor, ego: Tensor, rows_targets: list[dict]) -> tuple[Tensor, Tensor]:
    """Per-sample smooth L1 losses of waypoints and ego state (zero without a target)."""
    lt, le = traj.new_zeros(len(rows_targets)), traj.new_zeros(len(rows_targets))
    scale = ego.new_tensor(EGO_SCALE)
    for k, t in enumerate(rows_targets):
        if "traj" in t:
            lt[k] = nn.functional.smooth_l1_loss(traj[k] / TRAJ_SCALE, traj.new_tensor(t["traj"]) / TRAJ_SCALE, beta=BETA)
        if "ego" in t:
            le[k] = nn.functional.smooth_l1_loss(ego[k] / scale, ego.new_tensor(t["ego"]) / scale, beta=BETA)
    return lt, le


def format_trajectory(traj: Tensor) -> str:
    """[6, 2] -> the answer text of a trajectory question."""
    return json.dumps([[round(float(x), 2), round(float(y), 2)] for x, y in traj.tolist()])

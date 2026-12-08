"""Generate ego-motion and planning questions (C1, E1, E2) from ego poses or DDD20 CAN bus signals."""

from __future__ import annotations

import json
import math

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .rows import Sequence, question_id, row, select_frames

HORIZONS = np.arange(500000, 3000001, 500000)
WINDOW = 500000
SPEED_TREND = ("increasing", "decreasing", "approximately_constant")
SPEED_TREND_OPTIONS = {"increasing": "A", "decreasing": "B", "approximately_constant": "C"}
C1_SPEED = ("Over the last 0.5 s, was our car speeding up, slowing down, or keeping about the same speed?\n"
            "A. Increasing\nB. Decreasing\nC. Approximately constant\nOutput only the option letter.")
C1_TURN = ("Over the last 0.5 s, how many degrees did our car turn? (positive means left)\n"
           "Output only the number with 2 decimal places, without units.")
E1_TASK = "Predict where our car will be over the next 3 s: give six (forward, left) positions in meters at 0.5 s intervals."
E1_FORMAT = "\nOutput only a JSON array of six [forward, left] positions in meters, with 2 decimal places per coordinate."
E2_TASK = ("Over the next 3 s, predict our car's speed trend and turning direction. Give a JSON object with longitudinal "
           "(increasing, decreasing, approximately_constant, or intermediate) and lateral (left, right, "
           "approximately_straight, or intermediate).")
E2_FORMAT = "\nOutput only the requested JSON object."
NAV_WORDS = {"left": "turn left", "right": "turn right", "straight": "go straight", "unknown": "no navigation command"}
NAV_WINDOW = {"av2": (30.0, 6.0), "nuscenes": (30.0, 6.0), "m3ed": (50.0, 10.0), "ddd20": (50.0, 10.0)}

TASKS = {"m3ed": ("C1", "E1", "E2"), "nuscenes": ("C1", "E1", "E2"), "av2": ("C1", "E1", "E2"), "ddd20": ("E1",)}


def anchors(ego_t: np.ndarray, rgb_t: np.ndarray):
    """Anchor times: the last frame before each 0.5 s step, with poses covering [t - 0.5 s, t + 3 s] densely."""
    ts, last = ego_t, -1
    for nominal in range(int(ts[0]) + 500000, int(ts[-1]) - 3000000, 500000):
        i = int(np.searchsorted(rgb_t, nominal, side="right")) - 1
        if i < 0:
            continue
        t = int(rgb_t[i])
        if t == last or t - 500000 < ts[0] or t + 3000000 > ts[-1]:
            continue
        last = t
        interval = ts[max(0, np.searchsorted(ts, t - 500000) - 1):np.searchsorted(ts, t + 3000000) + 1]
        if len(interval) < 2 or np.max(np.diff(interval)) > 200000:
            continue
        yield t


class Motion:
    """Positions, heading and future waypoints interpolated from the ego poses."""

    def __init__(self, seq: Sequence) -> None:
        self.seq, self.e = seq, seq.ego()
        self.ts = self.e["t"]
        self.yaw = np.unwrap(self.e["yaw"])
        self.cols = ("x", "y") if seq.simulated else ("x", "z")
        self.sign = 1 if seq.simulated else -1  # left positive
        if seq.simulated:
            rotations = Rotation.from_quat(np.stack([self.e[k] for k in ("qx", "qy", "qz", "qw")], axis=-1))
            self.rotation_at = Slerp((self.ts.astype(np.float64) - float(self.ts[0])) / 1e6, rotations)

    def at(self, t):
        return np.stack([np.interp(t, self.ts, self.e[k]) for k in self.cols], axis=-1)

    def labels(self, t: int) -> dict:
        ts, e = self.ts, self.e
        p = self.at(np.array([t - 500000, t - 250000, t]))
        speeds = np.linalg.norm(np.diff(p, axis=0), axis=1) / .25
        delta = float(speeds[1] - speeds[0])
        turn = self.sign * float(np.degrees(np.interp(t, ts, self.yaw) - np.interp(t - 500000, ts, self.yaw)))
        y = float(np.interp(t, ts, self.yaw))
        d = self.at(t + HORIZONS) - self.at(t)
        wp = np.stack([d[:, 0] * math.sin(y) + d[:, 1] * math.cos(y), -d[:, 0] * math.cos(y) + d[:, 1] * math.sin(y)], axis=-1)
        if self.seq.simulated:
            rotation = self.rotation_at([(t - float(ts[0])) / 1e6])[0]
            world = np.stack([np.interp(t + HORIZONS, ts, e[k]) - np.interp(t, ts, e[k]) for k in ("x", "y", "z")], axis=-1)
            wp = rotation.inv().apply(world)[:, :2]
        future_speed = float(np.linalg.norm(self.at(t + 3000000) - self.at(t + 2750000)) / .25)
        dv = future_speed - float(speeds[-1])
        dy = self.sign * float(np.degrees(np.interp(t + 3000000, ts, self.yaw) - y))
        return dict(
            speed_trend="increasing" if delta >= .25 else "decreasing" if delta <= -.25
            else "approximately_constant" if abs(delta) <= .075 else None,
            turn=round(turn, 3),
            waypoints=np.round(wp, 3).tolist(),
            longitudinal="increasing" if dv >= 1 else "decreasing" if dv <= -1
            else "approximately_constant" if abs(dv) <= .3 else "intermediate",
            lateral="left" if dy >= 5 else "right" if dy <= -5 else "approximately_straight" if abs(dy) <= 2 else "intermediate")

    def state(self, t: int):
        """Speed (m/s) and yaw rate (deg/s) from the poses at or before t; None without 0.5 s of recent poses."""
        e = self.e
        ts = e["t"].astype("i8")
        j = int(np.searchsorted(ts, t, side="right")) - 1
        if j < 1 or t - int(ts[j]) > 200000:
            return None
        i = max(0, int(np.searchsorted(ts, int(ts[j]) - 500000, side="left")))
        if i >= j:
            return None
        cols = ("x", "y", "z") if self.seq.simulated else ("x", "z")
        p = np.array([[e[k][a] for k in cols] for a in (i, j)])
        dt = (int(ts[j]) - int(ts[i])) / 1e6
        speed = float(np.linalg.norm(p[1] - p[0]) / dt)
        yaw_rate = self.sign * math.degrees(float(self.yaw[j] - self.yaw[i])) / dt
        return speed, yaw_rate

    def history(self, t: int):
        """Past positions at t - 3.0 ... t - 0.5 s in the current frame, and the current longitudinal acceleration."""
        e = self.e
        ts = e["t"].astype("i8")
        past = ts <= t
        cols = ("x", "y", "z") if self.seq.simulated else ("x", "z")
        xyz = np.column_stack([e[c] for c in cols])
        origin = np.array([np.interp(t, ts, v) for v in xyz.T])
        if self.seq.simulated:
            quats = np.column_stack([e[c] for c in ("qx", "qy", "qz", "qw")])
            j = np.searchsorted(ts, t)
            a, b = max(0, j - 1), min(len(ts) - 1, j)
            rot = Rotation.from_quat(quats[a]) if a == b else Slerp(ts[[a, b]].astype(float), Rotation.from_quat(quats[[a, b]]))([float(t)])[0]
            transform = rot.as_matrix().T[:2]
        else:
            yaw = np.interp(t, ts, np.unwrap(e["yaw"]))
            transform = np.array([[np.sin(yaw), np.cos(yaw)], [-np.cos(yaw), np.sin(yaw)]])

        def position(w):
            return np.array([np.interp(w, ts[past], v[past]) for v in xyz.T])

        points = []
        for w in t + np.arange(-3000000, 0, 500000):
            if ts[0] <= w <= ts[past][-1]:
                points.append(((int(w) - t) / 1e6, (transform @ (position(w) - origin)).tolist()))
        anchor = int(ts[past][-1])
        acc = None
        if anchor - 1000000 >= ts[0]:
            acc = float((transform @ (position(anchor) - 2 * position(anchor - 500000) + position(anchor - 1000000)))[0] / .25)
        return points, acc

    def navigation(self, t: int) -> str:
        """Navigation command for the no-ego-status prompt, from the path point 30 m / 6 s (or 50 m / 10 s for M3ED) ahead."""
        distance_m, horizon_s = NAV_WINDOW[self.seq.dataset]
        ts = self.e["t"].astype("i8")
        cols = ("x", "z", "yaw") if self.seq.dataset == "m3ed" else ("x", "y", "z", "qx", "qy", "qz", "qw")
        values = np.column_stack([self.e[c] for c in cols]).astype(float)
        if self.seq.dataset == "m3ed":
            values[:, 2] = np.unwrap(values[:, 2])
        end = contiguous_end(ts, t, 200000, horizon_s)
        grid = np.unique(np.r_[t, ts[(ts > t) & (ts < end)], end])
        rel, want = (ts - t).astype(float) / 1e6, (grid - t).astype(float) / 1e6
        if self.seq.dataset == "m3ed":
            pos = np.column_stack([np.interp(want, rel, values[:, j]) for j in (0, 1)])
            yaw = np.interp(0., rel, values[:, 2])
            frame = np.array([[np.sin(yaw), np.cos(yaw)], [-np.cos(yaw), np.sin(yaw)]])
        else:
            pos = np.column_stack([np.interp(want, rel, values[:, j]) for j in (0, 1, 2)])
            j = min(len(ts) - 1, int(np.searchsorted(ts, t)))
            i = max(0, j - 1)
            alpha = (t - int(ts[i])) / float(ts[j] - ts[i]) if i != j else 0.
            frame = quaternion_frame(values[i, 3:], values[j, 3:], alpha)
        xy = (pos - pos[0]) @ frame.T
        return path_command((grid - t) / 1e6, xy, distance_m, horizon_s)


def contiguous_end(ts: np.ndarray, t: int, gap: int, horizon_s: float) -> int:
    """Last time covered without a gap wider than ``gap``, up to the horizon."""
    horizon_us = int(round(horizon_s * 1e6))
    if t < ts[0] or t > ts[-1]:
        return t
    a = max(0, int(np.searchsorted(ts, t, side="right")) - 1)
    b = min(len(ts) - 1, int(np.searchsorted(ts, t + horizon_us)))
    bad = np.flatnonzero(np.diff(ts[a:b + 1]) > gap)
    if len(bad):
        return max(t, int(ts[a + int(bad[0])]))
    return min(t + horizon_us, int(ts[-1]))


def quaternion_frame(q0, q1, alpha: float) -> np.ndarray:
    """Shortest-path interpolation of two xyzw quaternions; returns world -> current ego (forward, left)."""
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    q0, q1 = q0 / np.linalg.norm(q0), q1 / np.linalg.norm(q1)
    dot = float(q0 @ q1)
    if dot < 0:
        q1, dot = -q1, -dot
    angle = np.arccos(np.clip(dot, -1, 1))
    q = (1 - alpha) * q0 + alpha * q1 if dot > 1 - 1e-12 else (np.sin((1 - alpha) * angle) * q0 + np.sin(alpha * angle) * q1) / np.sin(angle)
    x, y, z, w = q / np.linalg.norm(q)
    rot = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                    [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                    [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    return rot.T[:2]


def path_command(times_s, xy, distance_m: float, horizon_s: float) -> str:
    """Left, right, or straight command from the path chord at ``distance_m`` (or ``horizon_s``); unknown if shorter."""
    t, p = np.asarray(times_s, dtype=float), np.asarray(xy, dtype=float)
    end = min(horizon_s, float(t[-1]))
    inside = (t > 0) & (t < end)
    grid = np.unique(np.r_[0., t[inside], end])
    pts = np.column_stack([np.interp(grid, t, p[:, j]) for j in range(2)])
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    hits = np.flatnonzero(arc >= distance_m - 1e-9)
    if len(hits):
        j = int(hits[0])
        alpha = float(np.clip((distance_m - arc[j - 1]) / (arc[j] - arc[j - 1]), 0, 1))
        point = pts[j - 1] + alpha * (pts[j] - pts[j - 1])
    elif end >= horizon_s - 1e-9:
        point = pts[-1]
    else:
        return "unknown"
    if np.linalg.norm(point) <= 1e-6:
        return "unknown"
    angle = float(np.degrees(np.arctan2(point[1], point[0])))
    return "left" if angle > 30. + 1e-10 else "right" if angle < -30. - 1e-10 else "straight"


def trajectory_text(points) -> str:
    return "[" + ",".join("[" + ",".join(f"{v:.2f}" for v in p) + "]" for p in points) + "]"


def questions(seq: Sequence, split: str, tasks=("C1", "E1", "E2")):
    """All C1, E1 and E2 questions of one sequence (DDD20 has E1 only)."""
    if seq.dataset == "ddd20":
        yield from ddd20_questions(seq, split, tasks)
        return
    motion = Motion(seq)
    rgb_t, rgb_paths = seq.rgb()
    for t in anchors(motion.ts, rgb_t):
        if t - WINDOW < int(rgb_t[0]) or t > int(rgb_t[-1]):
            continue
        frames = select_frames(rgb_t, rgb_paths, t, WINDOW)
        if frames is None:
            continue
        lab = motion.labels(t)
        common = dict(seq=seq, split=split, t_us=t, frames=frames, window_us=WINDOW)
        if "C1" in tasks and lab["speed_trend"] is not None:
            letter = SPEED_TREND_OPTIONS[lab["speed_trend"]]
            yield row(id=question_id("C1", "speed_trend", seq.dataset, seq.group, seq.name, t, None, None, C1_SPEED),
                      task="C1", variant="speed_trend", question=C1_SPEED, answer=letter, metric="choice",
                      truth=letter, options=["A", "B", "C"], **common)
        if "C1" in tasks:
            text = f"{lab['turn']:.2f}"
            yield row(id=question_id("C1", "heading_change", seq.dataset, seq.group, seq.name, t, None, None, C1_TURN),
                      task="C1", variant="turn_angle", question=C1_TURN, answer=text, metric="angle",
                      truth=float(text), **common)
        if not {"E1", "E2"} & set(tasks):
            continue
        state = motion.state(t)
        if state is None:
            continue
        speed, yaw_rate = state
        lateral_end = float(lab["waypoints"][-1][1])
        nav = "turn left" if lateral_end > 2. else "turn right" if lateral_end < -2. else "go straight"
        ego_line = f"Navigation command: {nav}. Our car's current speed is {speed:.1f} m/s and yaw rate is {yaw_rate:.1f} deg/s. "
        no_ego_line = f"Navigation command: {NAV_WORDS[motion.navigation(t)]}. "
        evidence = {"ego_state": {"speed_mps": speed, "yaw_rate_dps": yaw_rate}}
        if "E1" in tasks:
            points, acc = motion.history(t)
            past = "; ".join(f"{dt:.1f}s: ({p[0]:.2f}, {p[1]:.2f})" for dt, p in points) or "unavailable"
            history = f"Past trajectory relative to the current car frame (forward, left), in meters, sampled every 0.5 s: {past}. "
            if len(points) < 6:
                history += f"Only {len(points)} of the six requested past points are available. "
            history += "Current longitudinal acceleration: " + (f"{acc:.2f} m/s^2." if acc is not None else "unavailable.")
            first = ego_line + E1_TASK + E1_FORMAT  # the question as first written, which the id hashes
            text = trajectory_text([[round(float(x), 2) for x in p] for p in lab["waypoints"]])
            yield row(id=question_id("E1", "future_waypoints", seq.dataset, seq.group, seq.name, t, None, None, first),
                      task="E1", variant=None, question=history + "\n" + first,
                      question_no_ego=no_ego_line + E1_TASK + E1_FORMAT, answer=text, metric="trajectory",
                      truth=json.loads(text), evidence=evidence, **common)
        if "E2" in tasks and "intermediate" not in (lab["longitudinal"], lab["lateral"]):
            first = ego_line + E2_TASK + E2_FORMAT
            truth = {"longitudinal": lab["longitudinal"], "lateral": lab["lateral"]}
            task_text = E2_TASK.replace(", or intermediate", "")
            yield row(id=question_id("E2", "future_motion", seq.dataset, seq.group, seq.name, t, None, None, first),
                      task="E2", variant=None, question=ego_line + task_text + E2_FORMAT,
                      question_no_ego=no_ego_line + task_text + E2_FORMAT,
                      answer=json.dumps(truth, separators=(",", ":")), metric="json", truth=truth,
                      evidence=evidence, **common)


# DDD20 has no poses; ego motion comes from CAN speed/steering via the fitted bicycle model (yaw_rate = k * v * steer).
MAX_CAN_GAP_US = 500000


def can_signal(e: np.ndarray, name: str):
    ok = np.isfinite(e[name])
    t, v = e["t"][ok].astype(np.int64), e[name][ok].astype(np.float64)
    order = np.argsort(t, kind="stable")
    return t[order], v[order]


def can_covered(ts: np.ndarray, t0: int, t1: int) -> bool:
    if len(ts) == 0 or ts[0] > t0 or ts[-1] < t1:
        return False
    pts = np.concatenate([[t0], ts[(ts >= t0) & (ts <= t1)], [t1]])
    return bool(np.diff(pts).max() <= MAX_CAN_GAP_US)


class CanMotion:
    def __init__(self, seq: Sequence) -> None:
        self.seq, self.e = seq, seq.ego()
        self.k = float(json.loads((seq.root / seq.dataset / "labels_summary.json").read_text())["steering_fit"]["k"])
        self.ts, self.tv = can_signal(self.e, "speed")
        self.ss, self.sv = can_signal(self.e, "steer")

    def anchors(self, rgb_t: np.ndarray):
        cov = json.loads((self.seq.dir / "coverage.json").read_text())
        bad = [tuple(x) for key in ("event_empty_intervals_ge1s_us", "clock_uncertain_intervals_us", "aps_gaps_gt1s_us")
               for x in cov.get(key, [])]
        lo, hi = cov["event_range_us"]
        seen = set()
        for nominal in range(int(rgb_t[0]) + 500000, int(rgb_t[-1]) - 3000000 + 1, 500000):
            t = int(rgb_t[int(np.searchsorted(rgb_t, nominal, side="right")) - 1])
            if t - 500000 < lo or t > hi or any(a < t and b > t - 500000 for a, b in bad):
                continue
            if not (can_covered(self.ts, t - 500000, t + 3000000) and can_covered(self.ss, t - 500000, t + 3000000)):
                continue
            j = int(np.searchsorted(rgb_t, t - 500000, side="left"))
            if j >= len(rgb_t) or int(rgb_t[j]) > t or t in seen:
                continue
            seen.add(t)
            yield t

    def waypoints(self, t: int):
        """Forward integration of the bicycle model at 50 ms steps; (forward, left) at 0.5 ... 3 s."""
        dt, psi, x, y, wp = 50000, 0.0, 0.0, 0.0, []
        for step_t in range(t, t + 3000000, dt):
            mid = step_t + dt / 2
            v = float(np.interp(mid, self.ts, self.tv))
            psi += self.k * v * math.radians(float(np.interp(mid, self.ss, self.sv))) * dt / 1e6
            x += v * math.cos(psi) * dt / 1e6
            y += v * math.sin(psi) * dt / 1e6
            if (step_t + dt - t) in HORIZONS:
                wp.append([round(x, 3), round(-y, 3)])
        return wp

    def state(self, t: int):
        """Last speed and steering samples at or before t (at most 0.5 s old); yaw rate from the bicycle model."""
        e = self.e
        ts = e["t"].astype("i8")
        j = int(np.searchsorted(ts, t, side="right")) - 1
        if j < 1 or t - int(ts[j]) > 200000:
            return None
        valid = np.flatnonzero((ts <= t) & np.isfinite(e["speed"]))
        steering = np.flatnonzero((ts <= t) & np.isfinite(e["steer"]))
        if not len(steering):
            return None
        speed = float(e["speed"][valid[-1]])
        if t - int(ts[valid[-1]]) > 500000 or t - int(ts[steering[-1]]) > 500000:
            return None
        return speed, -math.degrees(self.k * speed * math.radians(float(e["steer"][steering[-1]])))

    def history(self, t: int):
        """Past positions by backward integration of the same model, and the acceleration over the last 0.5 s."""
        e = self.e
        ts = e["t"].astype("i8")
        sv, st = (ts <= t) & np.isfinite(e["speed"]), (ts <= t) & np.isfinite(e["steer"])
        tv, tt = ts[sv], ts[st]
        lo = max(tv[0], tt[0])
        grid = np.arange(t, max(t - 3000000, lo) - 1, -50000)
        xy, theta = [np.zeros(2)], 0.
        for now in grid[:-1]:
            mid = now - 25000
            v = np.interp(mid, tv, e["speed"][sv])
            steer = np.interp(mid, tt, e["steer"][st])
            rate = -self.k * v * np.deg2rad(steer)
            heading = theta - rate * .025
            xy.append(xy[-1] - .05 * v * np.array([np.cos(heading), np.sin(heading)]))
            theta -= rate * .05
        xy = np.asarray(xy)
        points = []
        for w in t + np.arange(-3000000, 0, 500000):
            if len(grid) and w >= grid[-1]:
                points.append(((int(w) - t) / 1e6, [float(np.interp(w, grid[::-1], xy[::-1, j])) for j in range(2)]))
        acc = (np.interp(t, tv, e["speed"][sv]) - np.interp(t - 500000, tv, e["speed"][sv])) / .5 if t - 500000 >= tv[0] else None
        return points, acc

    def navigation(self, t: int) -> str:
        """As for the pose datasets, from the path integrated forward over 50 m / 10 s."""
        distance_m, horizon_s = NAV_WINDOW["ddd20"]
        e = self.e
        t_all = e["t"].astype("i8")
        sig = {}
        for key in ("speed", "steer"):
            ok = np.isfinite(e[key])
            sig[key] = (t_all[ok], np.asarray(e[key][ok], dtype=float))
        end = min(contiguous_end(sig[k][0], t, 500000, horizon_s) for k in ("speed", "steer"))
        grid = np.unique(np.r_[np.arange(t, end, 50000, dtype="i8"), end])
        xy, psi = [np.zeros(2)], 0.
        for a, b in zip(grid[:-1], grid[1:]):
            dt, mid = (int(b) - int(a)) / 1e6, (int(a) + int(b)) / 2
            v, steer = float(np.interp(mid, *sig["speed"])), float(np.interp(mid, *sig["steer"]))
            psi -= self.k * v * np.deg2rad(steer) * dt
            xy.append(xy[-1] + dt * v * np.array([np.cos(psi), np.sin(psi)]))
        return path_command((grid - t) / 1e6, xy, distance_m, horizon_s)


def ddd20_questions(seq: Sequence, split: str, tasks=("E1",)):
    """E1 questions of one DDD20 recording."""
    if "E1" not in tasks:
        return
    motion = CanMotion(seq)
    rgb_t, rgb_paths = seq.rgb()
    for t in motion.anchors(rgb_t):
        wp = motion.waypoints(t)
        # The window may start before the first frame (the first anchor of a recording); the four frames are then
        # chosen among the frames inside it.
        frames = select_frames(rgb_t, rgb_paths, t, WINDOW)
        state = motion.state(t) if frames is not None else None
        if state is None:
            continue
        speed, yaw_rate = state
        lateral_end = float(wp[-1][1])
        nav = "turn left" if lateral_end > 2. else "turn right" if lateral_end < -2. else "go straight"
        ego_line = f"Navigation command: {nav}. Our car's current speed is {speed:.1f} m/s and yaw rate is {yaw_rate:.1f} deg/s. "
        points, acc = motion.history(t)
        past = "; ".join(f"{dt:.1f}s: ({p[0]:.2f}, {p[1]:.2f})" for dt, p in points) or "unavailable"
        history = f"Past trajectory relative to the current car frame (forward, left), in meters, sampled every 0.5 s: {past}. "
        if len(points) < 6:
            history += f"Only {len(points)} of the six requested past points are available. "
        history += "Current longitudinal acceleration: " + (f"{acc:.2f} m/s^2." if acc is not None else "unavailable.")
        first = ego_line + E1_TASK + E1_FORMAT
        text = trajectory_text([[round(float(x), 2) for x in p] for p in wp])
        yield row(id=question_id("E1", "future_waypoints", seq.dataset, seq.group, seq.name, t, None, None, first),
                  seq=seq, split=split, t_us=t, task="E1", variant=None, question=history + "\n" + first,
                  question_no_ego=f"Navigation command: {NAV_WORDS[motion.navigation(t)]}. " + E1_TASK + E1_FORMAT,
                  answer=text, metric="trajectory", truth=json.loads(text),
                  evidence={"ego_state": {"speed_mps": speed, "yaw_rate_dps": yaw_rate}}, frames=frames, window_us=WINDOW)

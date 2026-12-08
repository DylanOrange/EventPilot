"""Generate nuScenes and Argoverse 2 object and lane questions (B6, D1, D4, D7) from 3D boxes and HD maps."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import h5py
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation, Slerp

from .rows import ID_GEOMETRY, Sequence, hash_id, question_id, rewritten_id, row, select_frames

TASKS = {"av2": ("B6", "D1", "D4", "D7"), "nuscenes": ("B6",)}

WINDOW = 500000
VARIANT = {"B6": ID_GEOMETRY, "D4": ID_GEOMETRY, "D1": "map_lane_center_entry_strict_2s",
           "D7": "map_adjacent_lane"}  # variant names inside the question id
AV2_VEHICLES = {"REGULAR_VEHICLE", "LARGE_VEHICLE", "BUS", "BOX_TRUCK", "TRUCK", "TRUCK_CAB", "VEHICULAR_TRAILER",
                "SCHOOL_BUS", "ARTICULATED_BUS"}
NUSCENES_VEHICLES = {"vehicle.car", "vehicle.truck", "vehicle.bus.bendy", "vehicle.bus.rigid", "vehicle.trailer",
                     "vehicle.construction", "vehicle.emergency.ambulance", "vehicle.emergency.police"}
D4_TEXT = ("If our car and the marked targets keep their current speeds and directions, which target will occupy "
           "overlapping space with our car at the same time within the next 3 s? Choose none if no marked target "
           "qualifies.")
# The single-target wording of the first version; its question ids name the targets of a D4 question.
D4_SINGLE = ("If our car and target A keep their current speeds and directions, will they occupy overlapping space at "
             "the same time over the next 3 s?\nA. Yes\nB. No\nOutput only the option letter.")
D4_NOISE_P95 = 0.18373851089363566  # 95th percentile of the speed of annotated parked or stopped vehicles, m/s
D4_MOVING = max(.3, 3 * D4_NOISE_P95)  # slower than D4_MOVING / 3 counts as parked
D4_SEED = 20261104
EGO_LENGTH_M, EGO_WIDTH_M = 4.084, 1.73  # rectangle of our car, centred at the ego reference point
D1_QUESTION = ("Over the last 2 s, did the center of target A move from an immediate neighboring lane into our lane?"
               "\nA. Yes\nB. No\nOutput only the option letter.")
D7_QUESTION = ("At the current time, which lane is the center of target A in?\nA. Our lane\nB. Lane immediately to our "
               "left\nC. Lane immediately to our right\nOutput only the option letter.")
B6_QUESTION = ("At the current time, is target A facing the same direction as our car, the opposite direction, or "
               "crosswise?\nA. Same direction\nB. Opposite direction\nC. Crosswise\nOutput only the option letter.")


def rotation(q_wxyz) -> np.ndarray:
    q = np.asarray(q_wxyz, float)
    return Rotation.from_quat(q[..., [1, 2, 3, 0]]).as_matrix()


class Track:
    def __init__(self, track_id, category, t_us, xyz, rot, dims):
        self.id, self.category, self.t_us, self.xyz, self.rot, self.dims = track_id, category, t_us, xyz, rot, dims


class World:
    """Annotated boxes and ego poses of one sequence, and the front camera that took its frames."""

    def __init__(self, seq: Sequence, tracks: list[Track], ego_t, ego_xyz, ego_rot) -> None:
        cal = seq.calib()
        self.seq, self.tracks = seq, tracks
        self.ego_t, self.ego_xyz, self.ego_rot = ego_t, ego_xyz, ego_rot
        self.K, self.rgb_to_event = np.asarray(cal["K_rgb"]), np.asarray(cal["rgb_to_event"])
        self.cam_rot, self.cam_t = rotation(cal["cam_to_ego_rotation_wxyz"]), np.asarray(cal["cam_to_ego_translation"])
        self.rgb_size, self.event_size = cal["rgb_size"], cal["event_size"]

    def pose(self, t):
        """Ego position and rotation at time t (linear / spherical interpolation); None outside the poses."""
        if t < self.ego_t[0] or t > self.ego_t[-1]:
            return None
        j = int(np.searchsorted(self.ego_t, t))
        if self.ego_t[j] == t:
            return self.ego_xyz[j], self.ego_rot[j]
        i = j - 1
        alpha = (t - self.ego_t[i]) / (self.ego_t[j] - self.ego_t[i])
        p = self.ego_xyz[i] * (1 - alpha) + self.ego_xyz[j] * alpha
        r = Slerp(self.ego_t[[i, j]].astype(float), Rotation.from_matrix(self.ego_rot[[i, j]]))([float(t)]).as_matrix()[0]
        return p, r

    def camera(self, p_world, t):
        """World points in the camera frame at time t."""
        ep, er = self.pose(t)
        return ((np.asarray(p_world) - ep) @ er - self.cam_t) @ self.cam_rot

    def project(self, p_world, t):
        """RGB and event pixel of a world point at time t; None unless it is in front and inside both frames."""
        pc = self.camera(p_world, t)
        if pc[2] <= 0:
            return None
        uv = self.K @ pc
        uv = uv[:2] / uv[2]
        h = self.rgb_to_event @ np.r_[uv, 1]
        ev = h[:2] / h[2]
        (w, hh), (ew, eh) = self.rgb_size, self.event_size
        if not (0 <= uv[0] < w and 0 <= uv[1] < hh and 0 <= ev[0] < ew and 0 <= ev[1] < eh):
            return None
        return uv, ev

    def box(self, track: Track, k: int, t):
        """Projected 3D box (unclipped xyxy, near depth, far depth) at time ``t``, or None if behind camera."""
        signs = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)])
        corners = (signs * np.asarray(track.dims[k]) / 2) @ np.asarray(track.rot[k]).T + track.xyz[k]
        pc = self.camera(corners, t)
        if np.any(pc[:, 2] <= .1):
            return None
        uv = pc @ self.K.T
        uv = uv[:, :2] / uv[:, 2:]
        return np.r_[uv.min(0), uv.max(0)].tolist(), float(pc[:, 2].min()), float(pc[:, 2].max())

    def clip(self, box):
        w, h = self.rgb_size
        return np.clip(box, [0, 0, 0, 0], [w, h, w, h]).tolist()


def av2_world(seq: Sequence) -> World:
    log = av2_log(seq)
    poses = pd.read_feather(log / "city_SE3_egovehicle.feather").sort_values("timestamp_ns")
    ego_t = poses.timestamp_ns.to_numpy(np.int64) // 1000
    _, first = np.unique(ego_t, return_index=True)
    poses, ego_t = poses.iloc[first], ego_t[first]
    world = World(seq, [], ego_t, poses[["tx_m", "ty_m", "tz_m"]].to_numpy(float),
                  rotation(poses[["qw", "qx", "qy", "qz"]].to_numpy(float)))
    annotations = pd.read_feather(log / "annotations.feather")
    for tid, g in annotations.groupby("track_uuid", sort=False):
        g = g.sort_values("timestamp_ns")
        ts = g.timestamp_ns.to_numpy(np.int64) // 1000
        xyz, rot = [], []
        for t, p, r in zip(ts, g[["tx_m", "ty_m", "tz_m"]].to_numpy(float), rotation(g[["qw", "qx", "qy", "qz"]].to_numpy(float))):
            ep, er = world.pose(int(t))  # boxes are given in the ego frame of their sweep (always posed)
            xyz.append(er @ p + ep)
            rot.append(er @ r)
        world.tracks.append(Track(str(tid), str(g.category.iloc[0]), ts, np.asarray(xyz), np.asarray(rot),
                                  g[["length_m", "width_m", "height_m"]].to_numpy(float)))
    return world


@lru_cache(maxsize=1)
def nuscenes_tables(root: Path) -> dict:
    """Annotations of every nuScenes scene, grouped by scene name."""
    load = lambda name: json.loads((root / f"{name}.json").read_text())
    categories = {x["token"]: x["name"] for x in load("category")}
    instances = {x["token"]: categories[x["category_token"]] for x in load("instance")}
    samples = {x["token"]: x for x in load("sample")}
    scenes = {x["token"]: x["name"] for x in load("scene")}
    by_scene = {}
    for b in load("sample_annotation"):
        s = samples[b["sample_token"]]
        b["t_us"], b["category"] = s["timestamp"], instances[b["instance_token"]]
        by_scene.setdefault(scenes[s["scene_token"]], []).append(b)
    return by_scene


def nuscenes_root(raw: Path | None) -> Path:
    if raw is None:
        raise ValueError("--raw is required to read nuScenes annotations")
    for candidate in (raw / "nuscenes" / "v1.0-trainval", raw / "nuscenes" / "full" / "v1.0-trainval"):
        if candidate.is_dir():
            return candidate
    return raw / "nuscenes" / "v1.0-trainval"


def nuscenes_world(seq: Sequence) -> World:
    e = np.load(seq.dir / "labels" / "ego.npy")
    world = World(seq, [], e["t"].astype(np.int64), np.column_stack([e[k] for k in ("x", "y", "z")]),
                  rotation(np.column_stack([e[k] for k in ("qw", "qx", "qy", "qz")])))
    tracks = {}
    for b in nuscenes_tables(nuscenes_root(seq.raw)).get(seq.name, []):
        tracks.setdefault(b["instance_token"], []).append(b)
    for tid, bs in tracks.items():
        bs = sorted(bs, key=lambda b: b["t_us"])
        world.tracks.append(Track(tid, bs[0]["category"], np.array([b["t_us"] for b in bs], np.int64),
                                  np.array([b["translation"] for b in bs]), rotation(np.array([b["rotation"] for b in bs])),
                                  np.array([[b["size"][1], b["size"][0], b["size"][2]] for b in bs])))  # w,l,h -> l,w,h
    return world


def heading(target_forward, ego_forward):
    """Same / opposite / crosswise from the angle between two forward directions in the ground plane."""
    a, b = np.asarray(target_forward, float)[:2], np.asarray(ego_forward, float)[:2]
    if min(np.linalg.norm(a), np.linalg.norm(b)) < 1e-6:
        return None
    delta = float(np.degrees(np.arccos(np.clip(np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))))
    return "A" if delta < 30 else "B" if delta > 150 else "C" if 60 <= delta <= 120 else None


class View(NamedTuple):
    """One annotated vehicle box seen on frame t."""
    track: Track
    k: int  # index of the annotation in the track
    at: int  # annotation time
    t: int  # frame time
    frames: list
    ego_xyz: np.ndarray
    ego_rot: np.ndarray
    uv: np.ndarray  # projected centre, RGB pixels
    ev: np.ndarray  # projected centre, event pixels
    box: tuple  # (unclipped xyxy, near depth, far depth)

    def reference(self) -> dict:
        """The target as the question id records it."""
        return {"name": "A", "track_id": self.track.id, "rgb_point_xy": self.uv.tolist(),
                "event_point_xy": self.ev.tolist(), "reference_type": "projected_3d_center", "rgb_box_xyxy": self.box[0]}


def vehicle_views(world: World, seq: Sequence):
    """Visible vehicle annotations paired with the first frame within 100 ms that has 0.5 s of prior frames/events."""
    rgb_t, rgb_paths = seq.rgb()
    with h5py.File(seq.dir / seq.events_name, "r") as f:
        event_first, event_last = int(f["events/t"][0]), int(f["events/t"][-1])
    vehicles = AV2_VEHICLES if seq.dataset == "av2" else NUSCENES_VEHICLES
    at_time = {}  # annotation time -> every box annotated then (any class), for the occlusion test
    for tr in world.tracks:
        for k, at in enumerate(tr.t_us):
            at_time.setdefault(int(at), []).append((tr, k))
    occluders = {}
    for tr in world.tracks:
        if tr.category not in vehicles:
            continue
        for k, at in enumerate(tr.t_us):
            at = int(at)
            i = int(np.searchsorted(rgb_t, at))
            if i >= len(rgb_t) or rgb_t[i] - at > 100000:
                continue
            t = int(rgb_t[i])
            if t - WINDOW < event_first or t > event_last or t - rgb_t[0] < WINDOW:
                continue
            frames = select_frames(rgb_t, rgb_paths, t, WINDOW)
            pose = world.pose(t)
            if frames is None or pose is None:
                continue
            projected = world.project(tr.xyz[k], t)
            box = world.box(tr, k, t)
            if projected is None or box is None:
                continue
            uv, ev = projected
            if (at, t) not in occluders:
                occluders[at, t] = [(o.id, b) for o, j in at_time[at] if (b := world.box(o, j, t)) is not None]
            if any(oid != tr.id and ob[0][0] <= uv[0] <= ob[0][2] and ob[0][1] <= uv[1] <= ob[0][3] and ob[2] + 1. < box[1]
                   for oid, ob in occluders[at, t]):
                continue
            yield View(tr, k, at, t, frames, pose[0], pose[1], uv, ev, box)


def heading_questions(world: World, seq: Sequence, split: str):
    seen = set()
    for v in vehicle_views(world, seq):
        answer = heading(v.track.rot[v.k][:, 0], v.ego_rot[:, 0])
        if answer is None:
            continue
        qid = question_id("B6", VARIANT["B6"], seq.dataset, seq.group, seq.name, v.t, [v.reference()], [v.track.id],
                          B6_QUESTION)
        if qid in seen:
            continue
        seen.add(qid)
        yield row(id=qid, seq=seq, split=split, t_us=v.t, task="B6", variant=None, question=B6_QUESTION, answer=answer,
                  metric="choice", truth=answer, options=["A", "B", "C"], frames=v.frames, window_us=WINDOW,
                  targets=[{"name": "A", "box": world.clip(v.box[0]), "point": v.uv.tolist()}])


def causal_velocity(t_us, xyz, t, history=500000, min_span=300000):
    """Least-squares velocity over [t - 0.5 s, t] and max fit residual, or None if undersampled."""
    ts, p = np.asarray(t_us, np.int64), np.asarray(xyz, float)
    keep = (ts >= t - history) & (ts <= t)
    ts, p = ts[keep], p[keep]
    if len(ts) < 2 or int(ts[-1] - ts[0]) < min_span or np.diff(ts).max() > 550000:
        return None
    x = (ts - ts[-1]) / 1e6
    xx = x - x.mean()
    v = (xx[:, None] * (p - p.mean(0))).sum(0) / (xx @ xx)
    return v, float(np.linalg.norm(p - (p.mean(0) + (x - x.mean())[:, None] * v), axis=1).max())


def rectangle(center, forward, length, width):
    f = np.asarray(forward, float)[:2]
    f = f / np.linalg.norm(f)
    left = np.array([-f[1], f[0]])
    return np.array([np.asarray(center)[:2] + s * length / 2 * f + q * width / 2 * left
                     for s, q in ((-1, -1), (1, -1), (1, 1), (-1, 1))])


def intersect(a, b) -> bool:
    """Closed convex polygons overlap, edge contact included (separating axis test)."""
    for poly in (a, b):
        for p, q in zip(poly, np.roll(poly, -1, axis=0)):
            e = q - p
            axis = np.array([-e[1], e[0]])
            x, y = a @ axis, b @ axis
            if x.max() < y.min() - 1e-9 or y.max() < x.min() - 1e-9:
                return False
    return True


def overlap_grid(a, b, va, vb, times_a, times_b):
    """Whether rectangle a moved for times_a and rectangle b moved for times_b overlap (broadcast over the times)."""
    ta, tb = np.asarray(times_a, float), np.asarray(times_b, float)
    ok = np.ones(np.broadcast_shapes(ta.shape, tb.shape), dtype=bool)
    for poly in (a, b):
        for x, y in zip(poly, np.roll(poly, -1, axis=0)):
            edge = y - x
            axis = np.array([-edge[1], edge[0]])
            aa, bb = a @ axis, b @ axis
            av, bv = ta * (va @ axis), tb * (vb @ axis)
            ok &= (aa.max() + av >= bb.min() + bv - 1e-9) & (bb.max() + bv >= aa.min() + av - 1e-9)
    return ok


def clearance(a, b) -> float:
    """Smallest distance between two polygons (from each corner to each edge of the other), zero when they overlap."""
    if intersect(a, b):
        return 0.
    best = float("inf")
    for points, poly in ((a, b), (b, a)):
        edges = np.roll(poly, -1, axis=0) - poly
        d = points[:, None, :] - poly[None, :, :]  # corner minus edge start, for every corner and edge
        alpha = np.clip((d * edges).sum(-1) / (edges * edges).sum(-1), 0, 1)
        best = min(best, float(np.sqrt(((d - alpha[..., None] * edges) ** 2).sum(-1)).min()))
    return best


class Mover(NamedTuple):
    """A marked vehicle and our car as rectangles at the frame time, both moving at constant velocity."""
    id: str  # id of the single-target question; orders the distractors and the letters
    view: View
    box: list  # drawn box
    ego: np.ndarray
    target: np.ndarray
    ego_velocity: np.ndarray
    target_velocity: np.ndarray

    def overlaps(self) -> bool:
        """Do the two rectangles overlap at some time 0.1, 0.2, ..., 3.0 s?"""
        times = np.arange(1, 31) * .1
        return bool(overlap_grid(self.ego, self.target, self.ego_velocity, self.target_velocity, times, times).any())

    def hard_negative(self) -> bool:
        """The paths cross at different times, or the two pass within 2 m of each other."""
        times = np.arange(31) * .1
        hits = overlap_grid(self.ego, self.target, self.ego_velocity, self.target_velocity, times[:, None], times[None, :])
        if np.any(hits & (abs(times[:, None] - times[None, :]) > .100001)):
            return True
        return min(clearance(self.ego + t * self.ego_velocity, self.target + t * self.target_velocity)
                   for t in times[1:]) <= 2.

    def resembles(self, other: "Mover", size) -> bool:
        """Whether two vehicles have similar class, range, lateral offset, box area, and image position."""
        if self.view.track.category != other.view.track.category:
            return False
        c, cn, ego = self.target.mean(0), other.target.mean(0), self.ego.mean(0)
        rp, rn = np.linalg.norm(c - ego), np.linalg.norm(cn - ego)
        if abs(rp - rn) > max(5., min(rp, rn) * (1.5 - 1)):
            return False
        fw = np.asarray(self.view.ego_rot[:, 0], float)[:2]
        fw /= np.linalg.norm(fw)
        if abs((c - cn) @ np.array([-fw[1], fw[0]])) > 3.5:
            return False
        bp, bn = np.asarray(self.box, float), np.asarray(other.box, float)
        areas = [(v[2] - v[0]) * (v[3] - v[1]) for v in (bp, bn)]
        if min(areas) <= 0 or max(areas) / min(areas) > 2.:
            return False
        return bool(np.linalg.norm(((bp[:2] + bp[2:]) - (bn[:2] + bn[2:])) / 2 / np.asarray(size, float)) <= .20)


def movers(world: World, seq: Sequence):
    """Markable vehicles for D4 occupancy with reliable constant-velocity motion that do not already overlap ego."""
    w, h = world.rgb_size
    for v in vehicle_views(world, seq):
        fit, ego_fit = causal_velocity(v.track.t_us, v.track.xyz, v.t), causal_velocity(world.ego_t, world.ego_xyz, v.t)
        if fit is None or ego_fit is None or not marked(v.box[0], (w, h)):
            continue
        velocity, residual = fit
        speed = float(np.linalg.norm(velocity[:2]))
        if D4_MOVING / 3 < speed < D4_MOVING or residual > max(.25, D4_MOVING * .5):
            continue
        position = v.track.xyz[v.k] + velocity * ((v.t - v.at) / 1e6)  # the annotation moved to the frame time
        ego = rectangle(v.ego_xyz, v.ego_rot[:, 0], EGO_LENGTH_M, EGO_WIDTH_M)
        target = rectangle(position, v.track.rot[v.k][:, 0], v.track.dims[v.k][0], v.track.dims[v.k][1])
        if intersect(ego, target):
            continue
        sid = question_id("D4", VARIANT["D4"], seq.dataset, seq.group, seq.name, v.t, [v.reference()], [v.track.id],
                          D4_SINGLE)
        yield Mover(sid, v, world.clip(v.box[0]), ego, target, ego_fit[0][:2], velocity[:2])


def marked(box, size) -> bool:
    """Return the clipped target box if it lies inside the frame and is at least 12 px on its short side at 768 px."""
    w, h = size
    short = min(box[2] - box[0], box[3] - box[1]) * min(1., 768. / max(w, h))
    return short >= 12 and box[0] >= 0 and box[1] >= 0 and box[2] <= w and box[3] <= h


def occupancy_question(selected: list[Mover], seq: Sequence, split: str):
    """One question over 2-4 marked targets, at most one of which overlaps our car."""
    tids = sorted(m.view.track.id for m in selected)
    order = sorted(selected, key=lambda m: hash_id(D4_SEED, "letter", m.id, tids))
    letters = [chr(65 + i) for i in range(len(order))]
    none = chr(65 + len(order))
    answer = next((x for x, m in zip(letters, order) if m.overlaps()), none)
    question = D4_TEXT + "".join(f"\n{x}. Target {x}" for x in letters) + f"\n{none}. None of them\nOutput only the option letter."
    v = order[0].view
    return row(id=rewritten_id("multi_target_cv_overlap_3s", sorted(m.id for m in selected)), seq=seq,
               split=split, t_us=v.t, task="D4", variant=None, question=question, answer=answer, metric="choice",
               truth=answer, options=letters + [none], frames=v.frames, window_us=WINDOW,
               targets=[{"name": x, "box": m.box, "point": m.view.uv.tolist()} for x, m in zip(letters, order)])


def occupancy_questions(world: World, seq: Sequence, split: str):
    """Build positive and none-of-the-above D4 occupancy questions per frame with up to three distractors."""
    size = world.rgb_size
    by_frame = {}
    for m in movers(world, seq):
        frame = by_frame.setdefault(m.view.t, {})
        if m.view.track.id not in frame:
            frame[m.view.track.id] = m
    for t in sorted(by_frame):
        targets = sorted(by_frame[t].values(), key=lambda m: m.id)
        positives = [m for m in targets if m.overlaps()]
        negatives = [m for m in targets if not m.overlaps()]
        hard = {n.id for n in negatives if n.hard_negative()}
        out = {}
        for p in positives:
            tier = {n.id: 0 if n.id in hard and p.resembles(n, size) else 1 if n.id in hard else 2 for n in negatives}
            ns = sorted(negatives, key=lambda n: (tier[n.id], hash_id(D4_SEED, p.id, n.id)))
            for group in ([p] + ns[:3] if ns else None, ns[:4] if len(ns) >= 2 else None):
                if group:
                    q = occupancy_question(group, seq, split)
                    out[q["id"]] = q
        for qid in sorted(out):
            yield out[qid]


def av2_log(seq: Sequence) -> Path:
    if seq.raw is None:
        raise ValueError("--raw is required to read Argoverse 2 annotations and maps")
    log = seq.raw / "av2" / seq.group / seq.name
    return log if (log / "annotations.feather").exists() else seq.raw / "av2" / "sensor" / seq.group / seq.name


def inside(p, poly) -> bool:
    x, y = p
    hit = False
    for a, b in zip(poly, np.roll(poly, 1, axis=0)):
        if (a[1] > y) != (b[1] > y) and x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0]:
            hit = not hit
    return hit


def lane_entry(history, t_us, ego_lane, neighbours):
    """D1 answer from the lane history [(time ns, target lane, our lane)], or None when the 2 s are ambiguous."""
    history = sorted(history)
    end = t_us * 1000
    start = end - 2000000000

    def lane_at(t):  # the lanes at t, when the lookups on both sides of t (at most 150 ms apart) agree
        before, after = [x for x in history if x[0] <= t], [x for x in history if x[0] >= t]
        if not before or not after or after[0][0] - before[-1][0] > 150000000 or before[-1][1:] != after[0][1:]:
            return None
        return before[-1][1:]

    a, b = lane_at(start), lane_at(end)
    if a is None or b is None:
        return None
    within = [x for x in history if start <= x[0] <= end]
    if not within or any(x[2] != ego_lane for x in within) or a[1] != ego_lane or b[1] != ego_lane:
        return None
    if a[0] not in neighbours or b[0] not in (a[0], ego_lane):
        return None
    return "A" if b[0] == ego_lane else "B"


def lane_questions(world: World, seq: Sequence, split: str, tasks):
    log = av2_log(seq)
    maps = list((log / "map").glob("log_map_archive*.json"))
    if not maps:
        return
    lanes = json.loads(maps[0].read_text())["lane_segments"]
    polygons = {}  # lane id -> left boundary followed by the reversed right boundary
    for k, v in lanes.items():
        if not v["is_intersection"] and v["lane_type"] == "VEHICLE":
            left = np.array([[p["x"], p["y"]] for p in v["left_lane_boundary"]])
            right = np.array([[p["x"], p["y"]] for p in v["right_lane_boundary"]])
            polygons[k] = np.r_[left, right[::-1]]

    ids = list(polygons)
    lows = np.array([polygons[k].min(0) for k in ids]).reshape(-1, 2)
    highs = np.array([polygons[k].max(0) for k in ids]).reshape(-1, 2)

    def lane(p):  # the only lane polygon containing p, or None
        near = np.flatnonzero((p >= lows).all(1) & (p <= highs).all(1))
        hits = [ids[i] for i in near if inside(p, polygons[ids[i]])]
        return hits[0] if len(hits) == 1 else None

    poses = pd.read_feather(log / "city_SE3_egovehicle.feather").sort_values("timestamp_ns")
    pose_t = poses.timestamp_ns.to_numpy()
    camera_t = np.array(sorted(int(f.stem) for f in (log / "sensors/cameras/ring_front_center").glob("*.jpg")))
    intr = pd.read_feather(log / "calibration/intrinsics.feather").set_index("sensor_name").loc["ring_front_center"]
    ext = pd.read_feather(log / "calibration/egovehicle_SE3_sensor.feather").set_index("sensor_name").loc["ring_front_center"]
    cam_rot = Rotation.from_quat(ext[["qx", "qy", "qz", "qw"]].to_numpy(float)).as_matrix()
    cam_t = ext[["tx_m", "ty_m", "tz_m"]].to_numpy(float)
    width, height = float(intr.width_px), float(intr.height_px)
    band = round(width * 9 / 16)  # the frames are cropped to the central 16:9 band
    band_top = max(0, min(round(float(intr.cy_px) - band / 2), height - band))
    rgb_t, rgb_paths = seq.rgb()
    tracks = {tr.id: tr for tr in world.tracks}
    history, seen = {}, set()
    for t, g in pd.read_feather(log / "annotations.feather").groupby("timestamp_ns", sort=True):
        j = int(np.argmin(abs(pose_t - t)))
        if abs(int(pose_t[j]) - int(t)) > 20000000:
            continue
        pose = poses.iloc[j]
        rot = Rotation.from_quat(pose[["qx", "qy", "qz", "qw"]].to_numpy(float)).as_matrix()
        trans = pose[["tx_m", "ty_m", "tz_m"]].to_numpy(float)
        ego_lane = lane(trans[:2])
        c = int(np.argmin(abs(camera_t - t)))
        if abs(int(camera_t[c]) - int(t)) > 30000000 or ego_lane is None:
            continue
        left, right = str(lanes[ego_lane]["left_neighbor_id"]), str(lanes[ego_lane]["right_neighbor_id"])
        t_us = int(camera_t[c] // 1000)
        for tid, p_ego in zip(g.track_uuid.astype(str), g[["tx_m", "ty_m", "tz_m"]].to_numpy(float)):
            target_lane = lane((rot @ p_ego + trans)[:2])
            pc = cam_rot.T @ (p_ego - cam_t)
            if target_lane is None or pc[2] <= 1:
                continue
            u = float(intr.fx_px * pc[0] / pc[2] + intr.cx_px)
            v = float(intr.fy_px * pc[1] / pc[2] + intr.cy_px)
            if not (0 < u < width and band_top < v < band_top + band):
                continue
            past = history.get(tid, [])
            past.append((int(t), target_lane, ego_lane))
            history[tid] = [x for x in past if t - x[0] <= 2200000000]
            relation = "A" if target_lane == ego_lane else "B" if target_lane == left else "C" if target_lane == right else None
            if relation is None:
                continue
            asked = []
            if "D7" in tasks:
                asked.append(("D7", relation, WINDOW))
            old = [x for x in past if 1800000000 <= t - x[0] <= 2200000000]
            if "D1" in tasks and old and all(x[2] == ego_lane for x in past) and len(past) >= 15 \
                    and old[0][1] in (left, right) and target_lane in (ego_lane, old[0][1]):
                answer = lane_entry(past, t_us, ego_lane, {left, right})
                if answer is not None:
                    asked.append(("D1", answer, 4 * WINDOW))
            k = int(np.searchsorted(rgb_t, t_us))
            if not asked or k >= len(rgb_t) or rgb_t[k] != t_us:
                continue
            tr = tracks[tid]
            j = int(np.searchsorted(tr.t_us, int(t) // 1000))  # this annotation in the track, for the drawn box
            box = world.box(tr, j, t_us) if j < len(tr.t_us) and tr.t_us[j] == int(t) // 1000 else None
            if box is None:
                continue
            h = world.rgb_to_event @ np.r_[[u, v], 1.]
            reference = {"name": "A", "rgb_point_xy": [u, v], "event_point_xy": (h[:2] / h[2]).tolist()}
            for task, answer, window in asked:
                if t_us - window < rgb_t[0]:
                    continue
                frames = select_frames(rgb_t, rgb_paths, t_us, window)
                question = D1_QUESTION if task == "D1" else D7_QUESTION
                qid = question_id(task, VARIANT[task], seq.dataset, seq.group, seq.name, t_us, [reference], [tid], question)
                if frames is None or qid in seen:
                    continue
                seen.add(qid)
                yield row(id=qid, seq=seq, split=split, t_us=t_us, task=task, variant=None, question=question,
                          answer=answer, metric="choice", truth=answer, options=["A", "B"] if task == "D1" else ["A", "B", "C"],
                          frames=frames, window_us=window, targets=[{"name": "A", "box": world.clip(box[0]), "point": [u, v]}])


def questions(seq: Sequence, split: str, tasks=("B6",)):
    world = av2_world(seq) if seq.dataset == "av2" else nuscenes_world(seq)
    if "B6" in tasks:
        yield from heading_questions(world, seq, split)
    if "D4" in tasks:
        yield from occupancy_questions(world, seq, split)
    if "D1" in tasks or "D7" in tasks:
        yield from lane_questions(world, seq, split, tasks)

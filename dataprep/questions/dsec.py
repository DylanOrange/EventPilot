"""Generate DSEC spatial and heading questions (B1, B3, B4, B6) from DSEC-3DOD manual 3D boxes."""

from __future__ import annotations

import json
import math
import pickle
from collections import defaultdict

import h5py
import hdf5plugin  # noqa: F401  (registers the compression filter of the DSEC event files)
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .rows import ID_GEOMETRY, Sequence, question_id, row, select_frames

TASKS = {"dsec": ("B1", "B3", "B4", "B6")}
WINDOW = 500000
EVENT_SIZE, RGB_SIZE = (640, 480), (1440, 1080)
B1_TEXT = ("At the current time, how far is target A from our car, in meters?\n"
           "Output only the number with 1 decimal places, without units.")
B3_TEXT = ("At the current time, which is closer to our car, target A or target B?\n"
           "A. Target A\nB. Target B\nOutput only the option letter.")
B4_TEXT = ("At the current time, how far apart are target A and target B, in meters?\n"
           "Output only the number with 1 decimal places, without units.")
B6_TEXT = ("At the current time, is target A facing the same direction as our car, the opposite direction, or crosswise?\n"
           "A. Same direction\nB. Opposite direction\nC. Crosswise\nOutput only the option letter.")
CORNER_SIGNS = np.array([[-1, -1, -1], [-1, 1, -1], [1, 1, -1], [1, -1, -1],
                         [-1, -1, 1], [-1, 1, 1], [1, 1, 1], [1, -1, 1]])


def distance(value: float) -> tuple[str, float]:
    """Answer text and value: rounded to 3 decimals when the labels were made, then to 1 decimal for the answer."""
    text = f"{round(value, 3):.1f}"
    return text, float(text)


class Annotation:
    """Labels, calibration and the original LiDAR boxes of one DSEC sequence."""

    def __init__(self, seq: Sequence) -> None:
        cal = json.loads((seq.dir / "calib.json").read_text())
        self.k_event, self.k_rgb = np.asarray(cal["K_camRect0"]), np.asarray(cal["K_camRect1"])
        self.event_to_rgb = np.asarray(cal["T_camRect1_camRect0"])
        self.lidar_to_rgb = self.event_to_rgb @ np.linalg.inv(np.asarray(cal["T_lidar_camRect0"]))
        self.lidar_to_event = np.linalg.inv(np.asarray(cal["T_lidar_camRect0"]))
        labels = np.load(seq.dir / "labels" / "boxes3d.npy")
        self.manual = labels[labels["source"] == 0]
        self.by_key = {(int(b["t"]), int(b["track_id"])): b for b in self.manual}
        self.lidar = self._lidar_boxes(seq)

    @staticmethod
    def _lidar_boxes(seq: Sequence) -> dict:
        """(time, track id) -> (LiDAR box, frame index) from the original DSEC-3DOD annotation files."""
        boxes = {}
        for chunk, frame, track_ids in original_frames(seq):
            frame_index = int(frame["image"]["event_0_path"].rsplit("/", 1)[-1].split(".")[0])
            for tid, box in zip(track_ids, frame["annos"]["gt_boxes_lidar"]):
                boxes[(int(frame["time_stamp"]), tid)] = (np.asarray(box, float), frame_index)
        return boxes

    def targets(self, t: int) -> list[tuple[int, np.ndarray, dict]]:
        """Manual boxes at time t whose centre is visible in both cameras: (track id, centre, id referent)."""
        out = []
        for b in self.manual[self.manual["t"] == t]:
            p = np.array([b["x"], b["y"], b["z"]], dtype=float)
            q = self.event_to_rgb[:3, :3] @ p + self.event_to_rgb[:3, 3]
            if not np.isfinite(p).all() or min(p[2], q[2]) <= 0:
                continue
            u, v = self.k_event @ p, self.k_rgb @ q
            u, v = u[:2] / u[2], v[:2] / v[2]
            if not (0 <= u[0] < EVENT_SIZE[0] and 0 <= u[1] < EVENT_SIZE[1] and 0 <= v[0] < RGB_SIZE[0] and 0 <= v[1] < RGB_SIZE[1]):
                continue
            ref = {"track_id": int(b["track_id"]), "event_point_xy": u.tolist(), "rgb_point_xy": v.tolist(),
                   "reference_type": "projected_3d_center"}
            out.append((int(b["track_id"]), p, ref))
        return out

    def box(self, t: int, track_id: int, frame_index: int) -> list[float] | None:
        """The original LiDAR box at (t, track) projected into the frame and clipped; None if not available."""
        found = self.lidar.get((t, track_id))
        if found is None or found[1] != frame_index:
            return None
        box, label = found[0], self.by_key.get((t, track_id))
        if label is None:
            return None
        if box.shape[0] < 7 or not np.isfinite(box[:7]).all() or np.any(box[3:6] <= 0):
            return None
        centre = self.lidar_to_event[:3, :3] @ box[:3] + self.lidar_to_event[:3, 3]
        if np.linalg.norm(centre - np.array([label["x"], label["y"], label["z"]])) > 0.001:
            return None
        c, s = math.cos(box[6]), math.sin(box[6])
        rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        pts = (CORNER_SIGNS * box[3:6] / 2) @ rot.T + box[:3]
        pts = pts @ self.lidar_to_rgb[:3, :3].T + self.lidar_to_rgb[:3, 3]
        if not np.isfinite(pts).all() or np.any(pts[:, 2] <= 0.01):
            return None
        uv = pts @ self.k_rgb.T
        uv = uv[:, :2] / uv[:, 2, None]
        clipped = np.clip(np.r_[uv.min(axis=0), uv.max(axis=0)], 0, [*RGB_SIZE, *RGB_SIZE])
        if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]:
            return None
        return clipped.tolist()


def _chunk_file(raw: Path | None, name: str) -> Path:
    if raw is None:
        raise ValueError("--raw is required to read DSEC-3DOD annotation files")
    fname = f"{name}_fov_bbox_lidar_check.pkl"
    for base in (raw / "dsec3dod", raw / "dsec3dod_validation" / "released"):
        path = base / name / fname
        if path.exists():
            return path
    return raw / "dsec3dod" / name / fname


def original_frames(seq: Sequence):
    """(chunk, annotated frame, track ids of its boxes) of the original DSEC-3DOD files, in file order."""
    ids = {(m["chunk"], int(m["source_obj_id"])): int(m["track_id"])
           for m in json.loads((seq.dir / "labels" / "track_id_mapping.json").read_text())}
    for chunk in json.loads((seq.dir / "labels" / "chunks.json").read_text()):
        name = chunk["chunk"]
        with _chunk_file(seq.raw, name).open("rb") as f:
            for frame in pickle.load(f):
                yield name, frame, [ids[(name, int(oid))] for oid in frame["annos"]["obj_ids"]]


def heading_offset(seq: Sequence) -> float | None:
    """Median angle (deg) between camera forward and driving direction on straight drives, or None if unstable."""
    lidar_cam = np.asarray(json.loads((seq.dir / "calib.json").read_text())["T_lidar_camRect0"])
    angles, direct, inverse = [], [], []
    for _, frames in _by_chunk(seq):
        static = defaultdict(list)
        for frame in frames:
            pose = np.asarray(frame["pose"])
            for oid, b, v in zip(frame["annos"]["obj_ids"], frame["annos"]["gt_boxes_lidar"], frame["annos"]["velocity"]):
                if np.linalg.norm(v) < 1e-6:
                    static[int(oid)].append((int(frame["time_stamp"]), (pose @ np.r_[b[:3], 1])[:3],
                                             (np.linalg.inv(pose) @ np.r_[b[:3], 1])[:3]))
        for track in static.values():
            for a, b in zip(track, track[1:]):
                dt = (b[0] - a[0]) / 1e6
                if .08 < dt < .12:
                    direct.append(np.linalg.norm(b[1] - a[1]) / dt)
                    inverse.append(np.linalg.norm(b[2] - a[2]) / dt)
        for a, b in zip(frames, frames[1:]):
            dt = (int(b["time_stamp"]) - int(a["time_stamp"])) / 1e6
            if not .08 < dt < .12:
                continue
            pa, pb = np.asarray(a["pose"]) @ lidar_cam, np.asarray(b["pose"]) @ lidar_cam
            d, f, g = pb[:2, 3] - pa[:2, 3], pa[:2, 2], pb[:2, 2]
            yaw_rate = np.degrees(np.arctan2(f[0] * g[1] - f[1] * g[0], f @ g)) / dt
            if np.linalg.norm(d) / dt > 3 and abs(yaw_rate) < 1:
                angles.append(np.degrees(np.arctan2(f[0] * d[1] - f[1] * d[0], f @ d)))
    angles = np.asarray(angles, float)
    if len(angles) < 20 or len(direct) < 20:
        return None
    median = float(np.median(angles))
    if abs(median) >= 10 or float(np.quantile(np.abs(angles - median), .95)) >= 5:
        return None
    if not (np.median(direct) < .5 and np.median(inverse) > max(.5, 3 * np.median(direct))):
        return None
    return median


def _by_chunk(seq: Sequence):
    frames = defaultdict(list)
    for chunk, frame, _ in original_frames(seq):
        frames[chunk].append(frame)
    return frames.items()


class Scene:
    """Our poses and the annotated objects of one DSEC sequence in world coordinates, from the original files."""

    def __init__(self, seq: Sequence, offset_deg: float) -> None:
        cal = json.loads((seq.dir / "calib.json").read_text())
        lidar_cam = np.asarray(cal["T_lidar_camRect0"])
        forward = lidar_cam[:3, 2]
        body = Rotation.from_euler("z", np.arctan2(forward[1], forward[0]) + np.radians(offset_deg)).as_matrix()
        lidar_rgb = lidar_cam @ np.linalg.inv(np.asarray(cal["T_camRect1_camRect0"]))
        # camera to body: the rotation goes through a quaternion, as in the original pipeline
        self.cam_rotation = Rotation.from_quat(Rotation.from_matrix(body.T @ lidar_rgb[:3, :3]).as_quat()).as_matrix()
        self.cam_translation = body.T @ lidar_rgb[:3, 3]
        self.k_rgb, self.k_event = np.asarray(cal["K_camRect1"]), np.asarray(cal["K_camRect0"])
        self.rgb_to_event_cam = np.linalg.inv(np.asarray(cal["T_camRect1_camRect0"]))
        poses, groups = {}, defaultdict(dict)
        for _, frame, track_ids in original_frames(seq):
            t, pose = int(frame["time_stamp"]), np.asarray(frame["pose"])
            poses[t] = pose
            for tid, category, b in zip(track_ids, frame["annos"]["name"], frame["annos"]["gt_boxes_lidar"]):
                groups[tid][t] = (t, (pose @ np.r_[b[:3], 1])[:3],
                                  pose[:3, :3] @ Rotation.from_euler("z", float(b[6])).as_matrix(), np.asarray(b[3:6]), str(category))
        self.ego_t = np.array(sorted(poses), np.int64)
        self.ego_xyz = np.array([poses[t][:3, 3] for t in self.ego_t])
        self.ego_rotation = np.array([poses[t][:3, :3] @ body for t in self.ego_t])
        self.tracks = []  # (track id, category, times, centres, rotations, dimensions)
        for tid, values in groups.items():
            values = sorted(values.values(), key=lambda v: v[0])
            self.tracks.append((tid, values[0][4], np.array([v[0] for v in values], np.int64),
                                np.array([v[1] for v in values]), np.array([v[2] for v in values]),
                                np.array([v[3] for v in values])))

    def pose(self, t: int):
        if t < self.ego_t[0] or t > self.ego_t[-1]:
            return None
        j = int(np.searchsorted(self.ego_t, t))
        if self.ego_t[j] == t:
            return self.ego_xyz[j], self.ego_rotation[j]
        i = j - 1
        alpha = (t - self.ego_t[i]) / (self.ego_t[j] - self.ego_t[i])
        rotation = Slerp(self.ego_t[[i, j]].astype(float), Rotation.from_matrix(self.ego_rotation[[i, j]]))([float(t)])
        return self.ego_xyz[i] * (1 - alpha) + self.ego_xyz[j] * alpha, rotation.as_matrix()[0]

    def camera(self, world, pose):
        return ((np.asarray(world) - pose[0]) @ pose[1] - self.cam_translation) @ self.cam_rotation

    def project(self, world, pose):
        """Frame and event-image pixels of a world point, or None if it is behind a camera or outside an image."""
        pc = self.camera(world, pose)
        if pc[2] <= 0:
            return None
        uv = self.k_rgb @ pc
        uv = uv[:2] / uv[2]
        pe = (self.rgb_to_event_cam @ np.r_[pc, 1])[:3]
        if pe[2] <= 0:
            return None
        ev = self.k_event @ pe
        ev = ev[:2] / ev[2]
        if not (0 <= uv[0] < RGB_SIZE[0] and 0 <= uv[1] < RGB_SIZE[1] and 0 <= ev[0] < EVENT_SIZE[0] and 0 <= ev[1] < EVENT_SIZE[1]):
            return None
        return uv, ev

    def box_extent(self, centre, rotation, dims, pose):
        """Unclipped image box and camera depth range of a 3D box, or None if a corner is within 0.1 m of the camera."""
        signs = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)])
        pc = self.camera((signs * np.asarray(dims) / 2) @ np.asarray(rotation).T + centre, pose)
        if np.any(pc[:, 2] <= .1):
            return None
        uv = pc @ self.k_rgb.T
        uv = uv[:, :2] / uv[:, 2:]
        return np.r_[uv.min(0), uv.max(0)].tolist(), float(pc[:, 2].min()), float(pc[:, 2].max())


def heading_label(target_forward, ego_forward):
    a, b = np.asarray(target_forward, float)[:2], np.asarray(ego_forward, float)[:2]
    if min(np.linalg.norm(a), np.linalg.norm(b)) < 1e-6:
        return None
    delta = float(np.degrees(np.arccos(np.clip(np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))))
    return "A" if delta < 30 else "B" if delta > 150 else "C" if 60 <= delta <= 120 else None


def heading_questions(seq: Sequence, split: str, ann: Annotation):
    offset = heading_offset(seq)
    if offset is None:
        return
    scene = Scene(seq, offset)
    rgb_t, rgb_paths = seq.rgb()
    with h5py.File(seq.dir / seq.events_name, "r") as f:
        shift = int(f["t_offset"][()]) if "t_offset" in f else 0
        event_first, event_last = int(f["events/t"][0]) + shift, int(f["events/t"][-1]) + shift
    at_time = defaultdict(list)  # annotation time -> every annotated object (any class), which may hide a target
    for track in scene.tracks:
        for k, tt in enumerate(track[2]):
            at_time[int(tt)].append((track, k))
    for tid, category, times, centres, rotations, dims in scene.tracks:
        if category != "Vehicle":
            continue
        for j, at in enumerate(times):
            ci = int(np.searchsorted(rgb_t, at))
            if ci >= len(rgb_t) or rgb_t[ci] - at > 100000:
                continue
            t = int(rgb_t[ci])
            if t - WINDOW < event_first or t > event_last or t - rgb_t[0] < WINDOW:
                continue
            frames = select_frames(rgb_t, rgb_paths, t, WINDOW)
            pose = scene.pose(t)
            if frames is None or pose is None:
                continue
            projected = scene.project(centres[j], pose)
            extent = scene.box_extent(centres[j], rotations[j], dims[j], pose)
            if projected is None or extent is None:
                continue
            uv, ev = projected
            if any(other[0] != tid and (o := scene.box_extent(other[3][k], other[4][k], other[5][k], pose)) is not None
                   and o[0][0] <= uv[0] <= o[0][2] and o[0][1] <= uv[1] <= o[0][3] and o[2] + 1. < extent[1]
                   for other, k in at_time[int(at)]):
                continue
            answer = heading_label(rotations[j][:, 0], pose[1][:, 0])
            box = ann.box(t, tid, ci)
            if answer is None or box is None:
                continue
            ref = {"name": "A", "track_id": str(tid), "rgb_point_xy": uv.tolist(), "event_point_xy": ev.tolist(),
                   "reference_type": "projected_3d_center", "rgb_box_xyxy": extent[0]}
            yield row(id=question_id("B6", ID_GEOMETRY, seq.dataset, split, seq.name, t, [ref], [str(tid)], B6_TEXT),
                      seq=seq, split=split, t_us=t, task="B6", variant=None, question=B6_TEXT, answer=answer,
                      metric="choice", truth=answer, options=["A", "B", "C"], frames=frames, window_us=WINDOW,
                      targets=[{"name": "A", "box": box, "point": uv.tolist()}])


def questions(seq: Sequence, split: str, tasks=TASKS["dsec"]):
    ann = Annotation(seq)
    if "B6" in tasks:
        yield from heading_questions(seq, split, ann)
    rgb_t, rgb_paths = seq.rgb()
    on_frame = {int(t): i for i, t in enumerate(rgb_t)}
    for t in np.unique(ann.manual["t"]):
        t = int(t)
        if t not in on_frame or t - WINDOW < int(rgb_t[0]):
            continue
        frames = select_frames(rgb_t, rgb_paths, t, WINDOW)
        if frames is None:
            continue
        eligible = ann.targets(t)
        boxes = {tid: ann.box(t, tid, on_frame[t]) for tid, _, _ in eligible}
        for i, (tid, p, ref) in enumerate(eligible):
            refs, marks = [dict(ref, name="A")], [(tid, ref)]
            r = float(np.linalg.norm(p))
            specs = [("B1", B1_TEXT, *distance(r), "distance", None)]
            if len(eligible) > 1:
                other, q, oref = eligible[(i + 1) % len(eligible)]
                refs.append(dict(oref, name="B"))
                marks.append((other, oref))
                delta = r - float(np.linalg.norm(q))
                if abs(delta) > 1:
                    letter = "A" if delta < 0 else "B"
                    specs.append(("B3", B3_TEXT, letter, letter, "choice", ["A", "B"]))
                specs.append(("B4", B4_TEXT, *distance(float(np.linalg.norm(p - q))), "distance", None))
            if any(boxes[k] is None for k, _ in marks):
                continue
            targets = [{"name": name, "box": boxes[k], "point": m["rgb_point_xy"]} for name, (k, m) in zip("AB", marks)]
            for task, text, answer, truth, metric, options in specs:
                if task not in tasks:
                    continue
                yield row(id=question_id(task, None, seq.dataset, split, seq.name, t, refs, None, text),
                          seq=seq, split=split, t_us=t, task=task, variant=None, question=text, answer=answer,
                          metric=metric, truth=truth, options=options, frames=frames, window_us=WINDOW, targets=targets)

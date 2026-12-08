"""Generate M3ED road-user questions (B6, B8, B12, B13, C2, D2, D4) from 3D boxes and ego poses."""

from __future__ import annotations

import math

import h5py
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .rows import Sequence, question_id, rewritten_id, row, select_frames

try:
    import hdf5plugin  # noqa: F401  (compressed datasets in the original M3ED files)
except ImportError:
    pass

TASKS = {"m3ed": ("B6", "B8", "B12", "B13", "C2", "D2", "D4")}

WINDOW = 500000
MAX_GAP = 150000
RGB_SIZE = (1280, 800)
MIN_SCORE = 0.5
# Noise level of the speed and closing-speed estimates (m/s), measured on static targets of the training sequences.
NOISE = {"manual": {"speed": 0.5618995153872813, "closing": 0.2684628417008603},
         "mixed": {"speed": 0.5239345149844412, "closing": 0.24586381576450075}}
MOVING_MPS, STATIONARY_MPS = 1.5, 0.25

B8_TEXT = ("Over the last 0.5 s, what was target A's average speed, in m/s? (ignore our own motion)\n"
           "Output only the number with 2 decimal places, without units.")
C2_TEXT = ("Over the last 0.5 s, how fast was target A getting closer to our car, in m/s? (negative if moving away)\n"
           "Output only the number with 2 decimal places, without units.")
B13_TEXT = ("At the current time, is target A moving or stationary? (ignore our own motion)\n"
            "A. Moving\nB. Stationary\nOutput only the option letter.")
B12_TEXT = ("From now to 1 s in the future, by how many meters will the distance between target A and our car change? "
            "Negative means closer; positive means farther.\nOutput only the number in meters, with two decimal places.")
# The B12 id is derived from the id of an earlier version of the question (absolute distance in 1 s).
B12_ID_TEXT = ("In 1 s, how far will target A be from our car, in meters?\n"
               "Output only the number with 1 decimal places, without units.")
D2_TEXT = ("In the last 0.5 s, did target A move into our driving path ahead (up to 30 m)?\n"
           "A. Yes\nB. No\nOutput only the option letter.")
B6_TEXT = ("At the current time, is target A facing the same direction as our car, the opposite direction, or crosswise?\n"
           "A. Same direction\nB. Opposite direction\nC. Crosswise\nOutput only the option letter.")
D4_TEXT = ("If our car and target A keep their current speeds and directions, will they occupy overlapping space at the "
           "same time over the next 3 s?\nA. Yes\nB. No\nOutput only the option letter.")
VARIANT = {"B8": "ground_speed", "C2": "radial_closing", "B13": "ego_compensated_motion_state",
           "B12": "actual_future_ego_target_range", "D2": "center_corridor_entry", "B6": "real_manual_calibrated",
           "D4": "real_manual_calibrated"}
PATH_HALF_WIDTH, PATH_LENGTH = 1.75, 30.0
# D4 velocity-fit noise level (m/s) measured on static training cars; moving requires >= 3x this.
D4_NOISE = 0.8289036435616438
D4_MOVING = max(.3, 3 * D4_NOISE)
EGO_SIZE = (4.084, 1.73)


class Track:
    def __init__(self, tid: int, boxes: np.ndarray) -> None:
        self.id = tid
        self.t = boxes["t"].astype(np.int64)
        self.centre = np.stack([boxes["x"], boxes["y"], boxes["z"]], 1).astype(np.float64)
        self.size = np.stack([boxes["l"], boxes["w"], boxes["h"]], 1).astype(np.float64)
        self.yaw = boxes["yaw"].astype(np.float64)

    def at(self, t: int):
        """(centre, size, yaw) at time t, or None when t is not between two labels at most 150 ms apart."""
        i = int(np.searchsorted(self.t, t))
        if i < len(self.t) and self.t[i] == t:
            return self.centre[i], self.size[i], float(self.yaw[i])
        if i == 0 or i == len(self.t) or self.t[i] - self.t[i - 1] > MAX_GAP:
            return None
        w = (t - self.t[i - 1]) / (self.t[i] - self.t[i - 1])
        return (1 - w) * self.centre[i - 1] + w * self.centre[i], self.size[i], float(self.yaw[i])


class Scene:
    """Boxes, poses and calibration of one M3ED sequence."""

    def __init__(self, seq: Sequence) -> None:
        labels = seq.dir / "labels"
        path = labels / "boxes3d_filled.npy"
        self.labels = np.load(path if path.exists() else labels / "boxes3d.npy")
        self.native = native = self.labels[(self.labels["source"] == 0) | (self.labels["score"] >= MIN_SCORE)]
        self.tracks = []
        for tid in np.unique(native["track_id"]):
            b = native[native["track_id"] == tid]
            b = b[np.argsort(b["t"])]
            if len(b) >= 3:
                self.tracks.append(Track(int(tid), b))
        if seq.raw is None:
            raise ValueError("--raw is required to read M3ED calibration and pose files")
        nested = seq.raw / "m3ed" / seq.name / seq.name
        raw = nested if Path(f"{nested}_data.h5").exists() else seq.raw / "m3ed" / seq.name
        with h5py.File(f"{raw}_data.h5") as f:
            self.rgb_from_cam = np.linalg.inv(f["ovc/rgb/calib/T_to_prophesee_left"][:])
            self.fx, self.fy, self.cx, self.cy = f["ovc/rgb/calib/intrinsics"][:]
        with h5py.File(f"{raw}_pose_gt.h5") as f:
            self.pose_t_raw = f["ts"][:]
            self.pose_t = self.pose_t_raw.astype(np.float64)
            self.cam_poses = np.linalg.inv(f["Cn_T_C0"][:])
        self.slerp = Slerp(self.pose_t, Rotation.from_matrix(self.cam_poses[:, :3, :3]))
        self.rgb_t = seq.rgb()[0]
        cal = seq.calib()
        self.rgb_to_event = np.diag([0.5, 0.5, 1.0]) @ np.array(cal["rgb_to_event"])  # half-resolution event file

    def world_T_cam(self, t: int) -> np.ndarray:
        tt = float(np.clip(t, self.pose_t[0], self.pose_t[-1]))
        pose = np.eye(4)
        pose[:3, :3] = self.slerp([tt]).as_matrix()[0]
        pose[:3, 3] = [np.interp(tt, self.pose_t, self.cam_poses[:, k, 3]) for k in range(3)]
        return pose

    def project(self, pts: np.ndarray) -> np.ndarray:
        p = np.c_[pts, np.ones(len(pts))] @ self.rgb_from_cam.T
        return np.stack([self.fx * p[:, 0] / p[:, 2] + self.cx, self.fy * p[:, 1] / p[:, 2] + self.cy], 1)

    def to_event(self, uv) -> list[float]:
        h = self.rgb_to_event @ np.r_[uv, 1]
        return (h[:2] / h[2]).tolist()

    def source_codes(self, tid: int, start: int, end: int) -> list[int]:
        """Label sources (0 = manual) of a track in [start, end], over all labels including low-score detections."""
        mine = self.labels[self.labels["track_id"] == tid]
        return sorted(set(map(int, mine[(mine["t"] >= start) & (mine["t"] <= end)]["source"])))

    def box(self, tid: int, t: int) -> list[float] | None:
        """The 3D box of a track at time t projected into the RGB frame (xyxy, clipped to the image)."""
        boxes = np.sort(self.native[self.native["track_id"] == tid], order="t")
        ts = boxes["t"].astype(np.int64)
        i = int(np.searchsorted(ts, t))
        if i < len(ts) and int(ts[i]) == t:
            j, weight = i, 0.
        elif 0 < i < len(ts) and int(ts[i] - ts[i - 1]) <= MAX_GAP:
            j, weight = i - 1, float((t - int(ts[i - 1])) / int(ts[i] - ts[i - 1]))
        else:
            return None
        right, left = boxes[i], boxes[j]
        centre = np.array([float(left[k]) * (1 - weight) + float(right[k]) * weight for k in ("x", "y", "z")])
        l, w, h = (float(right[k]) for k in ("l", "w", "h"))
        yaw = float(right["yaw"])
        if not np.isfinite(np.r_[centre, l, w, h, yaw]).all() or min(l, w, h) <= 0:
            return None
        offsets = np.array([[x * w / 2, y * h / 2, z * l / 2] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
        c, s = np.cos(yaw), np.sin(yaw)
        rot = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        corners = (offsets @ rot.T + centre) @ self.rgb_from_cam[:3, :3].T + self.rgb_from_cam[:3, 3]
        if np.min(corners[:, 2]) <= .1:
            return None
        k = np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]])
        uv = corners @ k.T
        uv = uv[:, :2] / uv[:, 2:]
        if not np.isfinite(uv).all():
            return None
        width, height = RGB_SIZE
        clipped = np.clip(np.r_[uv.min(0), uv.max(0)], [0, 0, 0, 0], [width, height, width, height])
        if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]:
            return None
        return clipped.tolist()


def frames_at(seq: Sequence, t: int, window: int = WINDOW):
    ts, paths = seq.rgb()
    if t - window < int(ts[0]) or t > int(ts[-1]):
        return None
    return select_frames(ts, paths, t, window)


def ground_speed(cam: np.ndarray, poses: list[np.ndarray]) -> float:
    """Mean ground-plane speed of the two quarters, displacements in the current camera axes."""
    world = np.array([(pose @ np.r_[p, 1])[:3] for p, pose in zip(cam, poses)])
    d = (world[1:] - world[:-1]) @ poses[-1][:3, :3]
    return float((np.linalg.norm(d[:, [0, 2]], axis=1) / .25).mean())


def with_floor(value: float, noise: float) -> float:
    """Value rounded as stored (4 decimals, then 2), set to 0 when below the noise level."""
    value = round(value, 4)
    value = 0. if abs(value) < noise else value
    value = float(f"{value:.2f}")
    return 0. if abs(value) < noise else value


def native_range(scene: Scene, tid: int, t: int) -> tuple[float, int] | None:
    """Distance (float32, as stored) from the camera to the label-interpolated centre at t, and the class id."""
    boxes = np.sort(scene.native[scene.native["track_id"] == tid], order="t")
    ts = boxes["t"].astype("i8")
    if len(ts) == 0 or np.any(np.diff(ts) <= 0):
        return None
    j = int(np.searchsorted(ts, t))
    if j < len(ts) and int(ts[j]) == t:
        lo = hi = j
    elif j == 0 or j == len(ts) or int(ts[j] - ts[j - 1]) > MAX_GAP:
        return None
    else:
        lo, hi = j - 1, j
    if len(set(int(v) for v in boxes["class_id"][lo:hi + 1])) != 1:
        return None
    centre = np.column_stack([boxes[k] for k in ("x", "y", "z")])
    if lo == hi:
        p = centre[lo]
    else:
        w = (t - ts[lo]) / (ts[hi] - ts[lo])
        p = (1 - w) * centre[lo] + w * centre[hi]
    if not np.isfinite(p).all():
        return None
    return float(np.linalg.norm(p)), int(boxes["class_id"][lo])


def future_change(scene: Scene, tid: int, t: int) -> float | None:
    now, future = native_range(scene, tid, t), native_range(scene, tid, t + 1000000)
    if now is None or future is None or now[1] != future[1]:
        return None
    return future[0] - now[0]


def motion_questions(seq: Sequence, scene: Scene, split: str, tasks):
    pose_t = scene.pose_t_raw
    for tr in scene.tracks:
        idx = np.clip(np.searchsorted(scene.rgb_t, tr.t), 0, len(scene.rgb_t) - 1)
        left = np.maximum(0, idx - 1)
        idx = np.where(abs(scene.rgb_t[left] - tr.t) < abs(scene.rgb_t[idx] - tr.t), left, idx)
        for k in np.unique(idx):
            t = int(scene.rgb_t[k])
            times = [t - 500000, t - 250000, t]
            if times[0] < pose_t[0] or t > pose_t[-1] or min(abs(tr.t - t)) > 50000:
                continue
            hist = tr.t[(tr.t >= times[0]) & (tr.t <= t)]
            if len(hist) < 3 or np.max(np.diff(np.r_[times[0], hist, t])) > MAX_GAP:
                continue
            states = [tr.at(x) for x in times]
            if any(s is None for s in states):
                continue
            cam = np.array([s[0] for s in states])
            uv = scene.project(cam[-1:])[0]
            if cam[-1, 2] <= 0 or not (0 <= uv[0] < RGB_SIZE[0] and 0 <= uv[1] < RGB_SIZE[1]):
                continue
            frames = frames_at(seq, t)
            box = scene.box(tr.id, t)
            if frames is None or box is None:
                continue
            ref = {"name": "A", "track_id": tr.id, "rgb_point_xy": uv.tolist(), "event_point_xy": scene.to_event(uv),
                   "reference_type": "projected_center"}
            mark = [{"name": "A", "box": box, "point": ref["rgb_point_xy"]}]
            scope = "manual" if scene.source_codes(tr.id, t - 650000, t + 150000) == [0] else "mixed"
            speed = ground_speed(cam, [scene.world_T_cam(x) for x in times])
            closing = float((np.linalg.norm(cam[0]) - np.linalg.norm(cam[-1])) / .5)

            def emit(task, question, answer, metric, truth, options=None, id_=None):
                return row(id=id_ or question_id(task, VARIANT[task], seq.dataset, seq.group, seq.name, t, [ref],
                                                 None, question),
                           seq=seq, split=split, t_us=t, task=task, variant=None, question=question, answer=answer,
                           metric=metric, truth=truth, options=options, frames=frames, window_us=WINDOW, targets=mark)

            if "B8" in tasks:
                value = with_floor(speed, NOISE[scope]["speed"])
                yield emit("B8", B8_TEXT, f"{value:.2f}", "speed", value)
            if "C2" in tasks:
                value = with_floor(closing, NOISE[scope]["closing"])
                yield emit("C2", C2_TEXT, f"{value:.2f}", "speed", value)
            if "B13" in tasks and (speed > MOVING_MPS or speed < STATIONARY_MPS):
                noise = NOISE[scope]["speed"]
                letter = "B" if speed <= noise else "A" if speed >= max(MOVING_MPS, 3 * noise) else None
                if letter:
                    yield emit("B13", B13_TEXT, letter, "choice", letter, options=["A", "B"])
            if "B12" in tasks and tr.at(t + 1000000) is not None and t + 1000000 <= pose_t[-1]:
                change = future_change(scene, tr.id, t)
                if change is not None and np.isfinite(change):
                    old = question_id("B12", VARIANT["B12"], seq.dataset, seq.group, seq.name, t, [ref], None,
                                      B12_ID_TEXT)
                    yield emit("B12", B12_TEXT, f"{change:.2f}", "distance_change", change,
                               id_=rewritten_id(old, "future_range_delta_1s"))


def cuboid(centre, size, yaw) -> np.ndarray:
    """8 corners of a box in the camera frame (yaw 0 = +z)."""
    l, w, h = size
    fwd = np.array([math.sin(yaw), 0.0, math.cos(yaw)])
    lat = np.array([math.cos(yaw), 0.0, -math.sin(yaw)])
    up = np.array([0.0, 1.0, 0.0])
    return np.array([centre + a * l / 2 * fwd + b * w / 2 * lat + c * h / 2 * up
                     for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)])


def visible_box(scene: Scene, centre, size, yaw) -> list[float] | None:
    """Projected box when the target is at least 2 m away, 24 px large and 2 % of the width away from the border."""
    if centre[2] < 2.0:
        return None
    corners = cuboid(centre, size, yaw)
    if (corners[:, 2] < 0.5).any():
        return None
    uv = scene.project(corners)
    width, height = RGB_SIZE
    x0, y0 = uv.min(0)
    x1, y1 = uv.max(0)
    m = 0.02 * width
    if x0 < m or y0 < m or x1 > width - m or y1 > height - m or min(x1 - x0, y1 - y0) < 24.0:
        return None
    return [float(x0), float(y0), float(x1), float(y1)]


def path_questions(seq: Sequence, scene: Scene, split: str):
    ego_t = np.load(seq.dir / "labels" / "ego.npy")["t"]
    last = -1000000
    for t in map(int, scene.rgb_t):
        if t - last < 500000 or t < 500000:
            continue
        last = t
        ts = np.linspace(t - 500000, t, 6).astype(np.int64)
        if ts[0] < ego_t[0] or t > ego_t[-1]:
            continue
        support = ego_t[max(0, np.searchsorted(ego_t, ts[0]) - 1):np.searchsorted(ego_t, t) + 1]
        if len(support) < 2 or np.max(np.diff(support)) > 200000:
            continue
        poses = np.array([scene.world_T_cam(int(x)) for x in ts])
        relative = np.linalg.inv(poses[-1]) @ poses
        frames = None
        for tr in scene.tracks:
            states = [tr.at(int(x)) for x in ts]
            if any(s is None for s in states):
                continue
            producer_box = visible_box(scene, *states[-1])
            if producer_box is None:
                continue
            labels = scene.labels[scene.labels["track_id"] == tr.id]
            if not np.any((labels["t"] >= ts[0] - 150000) & (labels["t"] <= t + 150000)):
                continue
            points = np.array([(pose @ np.r_[s[0], 1])[:3] for pose, s in zip(relative, states)])
            inside = (abs(points[:, 0]) <= PATH_HALF_WIDTH) & (points[:, 2] > 0) & (points[:, 2] <= PATH_LENGTH)
            enter = not inside[0] and inside[-1] and np.any(np.diff(inside.astype(int)) == 1)
            frames = frames or frames_at(seq, t)
            box = scene.box(tr.id, t)
            if frames is None or box is None:
                continue
            ref = {"name": "A", "rgb_box_xyxy": producer_box, "track_id": tr.id}
            letter = "A" if enter else "B"
            yield row(id=question_id("D2", VARIANT["D2"], seq.dataset, seq.group, seq.name, t, [ref], [tr.id], D2_TEXT),
                      seq=seq, split=split, t_us=t, task="D2", variant=None, question=D2_TEXT, answer=letter,
                      metric="choice", truth=letter, options=["A", "B"], frames=frames, window_us=WINDOW,
                      targets=[{"name": "A", "box": box}])


def heading_offset(scene: Scene) -> float | None:
    """Median angle (deg) between camera forward and travel direction on straight drives, or None if unstable."""
    t = scene.pose_t_raw.astype(np.int64)
    poses = scene.cam_poses
    ids = np.arange(0, len(t), max(1, int(round(500000 / np.median(np.diff(t))))))
    tt, pos, fwd = t[ids], poses[ids, :3, 3], poses[ids, :3, 2]
    down = np.median(poses[ids, :3, 1], axis=0)
    down /= np.linalg.norm(down)
    angles = []
    for j in range(1, len(ids)):
        dt = (tt[j] - tt[j - 1]) / 1e6
        d = pos[j] - pos[j - 1]
        d -= np.dot(d, down) * down
        f = fwd[j - 1] - np.dot(fwd[j - 1], down) * down
        f /= np.linalg.norm(f)
        g = fwd[j] - np.dot(fwd[j], down) * down
        g /= np.linalg.norm(g)
        speed = np.linalg.norm(d) / dt
        yaw_rate = np.degrees(np.arctan2(np.dot(np.cross(f, g), down), np.dot(f, g))) / dt
        if speed > 3 and abs(yaw_rate) < 1:
            d /= np.linalg.norm(d)
            angles.append(np.degrees(np.arctan2(np.dot(np.cross(f, d), down), np.dot(f, d))))
    angles = np.asarray(angles, float)
    if len(angles) < 20:
        return None
    median = float(np.median(angles))
    if abs(median) >= 10 or float(np.quantile(np.abs(angles - median), .95)) >= 5:
        return None
    return median


def causal_velocity(t_us, xyz, anchor: int, history_us: int = 500000, min_span_us: int = 300000):
    """Least-squares velocity over [anchor - 0.5 s, anchor] and max fit residual, or None if undersampled."""
    t = np.asarray(t_us, dtype=np.int64)
    p = np.asarray(xyz, float)
    keep = (t >= anchor - history_us) & (t <= anchor)
    t, p = t[keep], p[keep]
    if len(t) < 2 or int(t[-1] - t[0]) < min_span_us or np.diff(t).max() > 550000:
        return None
    x = (t - t[-1]) / 1e6
    xx = x - x.mean()
    v = (xx[:, None] * (p - p.mean(0))).sum(0) / (xx @ xx)
    residual = float(np.linalg.norm(p - (p.mean(0) + (x - x.mean())[:, None] * v), axis=1).max())
    return v, residual


def rectangle(centre, forward, length, width) -> np.ndarray:
    f = np.asarray(forward, float)[:2]
    f = f / np.linalg.norm(f)
    left = np.array([-f[1], f[0]])
    return np.array([np.asarray(centre)[:2] + s * length / 2 * f + q * width / 2 * left
                     for s, q in ((-1, -1), (1, -1), (1, 1), (-1, 1))])


def overlap(a: np.ndarray, b: np.ndarray) -> bool:
    """Closed convex polygons intersect (separating axis test), edge contact included."""
    for poly in (a, b):
        for p, q in zip(poly, np.roll(poly, -1, axis=0)):
            e = q - p
            axis = np.array([-e[1], e[0]])
            x, y = a @ axis, b @ axis
            if x.max() < y.min() - 1e-9 or y.max() < x.min() - 1e-9:
                return False
    return True


def will_overlap(ego_forward, ego_velocity, target_centre, target_forward, target_velocity, target_size) -> bool:
    ego = rectangle(np.zeros(2), ego_forward, *EGO_SIZE)
    target = rectangle(target_centre, target_forward, target_size[0], target_size[1])
    return any(overlap(ego + s * np.asarray(ego_velocity)[:2], target + s * np.asarray(target_velocity)[:2])
               for s in np.arange(1, 31, dtype=float) * 0.1)


class LabelledCars:
    """Hand-labelled boxes per label time (projected without clipping) and hand-labelled tracks in world coordinates."""

    def __init__(self, seq: Sequence, scene: Scene) -> None:
        k = np.array([[scene.fx, 0, scene.cx], [0, scene.fy, scene.cy], [0, 0, 1]])
        self.frames = {int(t): [] for t in np.unique(scene.native["t"]).astype("i8")}
        for b in scene.native:
            pts = np.array([[x * float(b["w"]) / 2, y * float(b["h"]) / 2, z * float(b["l"]) / 2]
                            for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
            c, s = np.cos(float(b["yaw"])), np.sin(float(b["yaw"]))
            pts = pts @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]).T + [float(b[key]) for key in ("x", "y", "z")]
            pts = pts @ scene.rgb_from_cam[:3, :3].T + scene.rgb_from_cam[:3, 3]
            if np.min(pts[:, 2]) <= .1:
                continue
            uv = pts @ k.T
            uv = uv[:, :2] / uv[:, 2:]
            if not np.isfinite(uv).all():
                continue
            box = np.r_[uv.min(0), uv.max(0)].tolist()
            ends = np.array([[box[0], box[1], 1], [box[2], box[3], 1]]) @ scene.rgb_to_event.T
            self.frames[int(b["t"])].append(dict(
                track_id=int(b["track_id"]), class_id=int(b["class_id"]), rgb_box_xyxy=box,
                event_box_xyxy=(ends[:, :2] / ends[:, 2:]).reshape(-1).tolist(), depth_m=float(b["z"]),
                source=int(b["source"]), range_m=float(np.linalg.norm([b[key] for key in ("x", "y", "z")]))))
        manual = scene.labels[scene.labels["source"] == 0]
        pose_t = scene.pose_t_raw
        self.tracks = {}
        for tid in np.unique(manual["track_id"]):
            b = np.sort(manual[manual["track_id"] == tid], order="t")
            b = b[(b["t"] >= pose_t[0]) & (b["t"] <= pose_t[-1])]
            if len(b) < 4:
                continue
            t = b["t"].astype(np.int64)
            cam = np.column_stack([b[key] for key in ("x", "y", "z")]).astype(float)
            world = np.array([(scene.world_T_cam(int(x)) @ np.r_[p, 1])[:3] for x, p in zip(t, cam)])
            self.tracks[int(tid)] = dict(t=t, p=world, boxes=b, speeds=None)

    def recent_speeds(self, tid: int, t: int) -> tuple[list[float], list[int]]:
        tr = self.tracks[tid]
        if tr["speeds"] is None:
            tr["speeds"] = {int(x): float(np.linalg.norm(fit[0])) for x in tr["t"]
                            if (fit := causal_velocity(tr["t"], tr["p"], int(x))) is not None}
        times = [x for x in tr["speeds"] if t - 400000 <= x <= t]
        return [tr["speeds"][x] for x in times], times


def car_questions(seq: Sequence, scene: Scene, split: str, tasks):
    if not np.any(scene.labels["source"] == 0):
        return
    theta = heading_offset(scene)
    if theta is None:
        return
    theta = math.radians(theta)
    ego_forward = np.array([math.sin(theta), math.cos(theta)])
    cars = LabelledCars(seq, scene)
    if not cars.tracks:
        return
    index = {(int(b["t"]), tid): (j, b) for tid, tr in cars.tracks.items() for j, b in enumerate(tr["boxes"])}
    with h5py.File(seq.dir / seq.events_name) as f:
        first, last = int(f["events/t"][0]), int(f["events/t"][-1])
    event_w, event_h = seq.event_size()
    rgb_t = scene.rgb_t
    for at, boxes in cars.frames.items():
        if not any(b["source"] == 0 and b["class_id"] == 0 for b in boxes):
            continue
        ci = int(np.searchsorted(rgb_t, at))
        if ci >= len(rgb_t) or rgb_t[ci] - at > 100000:
            continue
        t = int(rgb_t[ci])
        if t - 500000 < first or t > last:
            continue
        frames = select_frames(rgb_t, seq.rgb()[1], t, WINDOW)
        if frames is None:
            continue
        for box in boxes:
            key = (at, box["track_id"])
            if box["source"] != 0 or box["class_id"] != 0 or key not in index:
                continue
            x0, y0, x1, y1 = box["rgb_box_xyxy"]
            if not (np.isfinite(box["rgb_box_xyxy"]).all() and y1 - y0 >= 40 and x1 > x0) or \
                    x0 <= 2 or y0 <= 2 or x1 >= RGB_SIZE[0] - 2 or y1 >= RGB_SIZE[1] - 2:
                continue
            eb = box["event_box_xyxy"]
            if not (0 <= (eb[0] + eb[2]) / 2 < event_w and 0 <= (eb[1] + eb[3]) / 2 < event_h):
                continue
            u, v = (x0 + x1) / 2, (y0 + y1) / 2
            if any(o["track_id"] != box["track_id"] and o["depth_m"] + .5 < box["depth_m"]
                   and o["rgb_box_xyxy"][0] <= u <= o["rgb_box_xyxy"][2]
                   and o["rgb_box_xyxy"][1] <= v <= o["rgb_box_xyxy"][3] for o in boxes):
                continue
            tid = box["track_id"]
            j, b = index[key]
            yaw = float(b["yaw"])
            target_forward = np.array([math.sin(yaw), math.cos(yaw)])
            drawn = None
            ref = dict(box, name="A")
            for task in ("B6", "D4"):
                if task not in tasks:
                    continue
                if task == "B6":
                    delta = math.degrees(math.acos(np.clip(target_forward @ ego_forward, -1, 1)))
                    letter = "A" if delta < 30 else "B" if delta > 150 else "C" if 60 <= delta <= 120 else None
                    text, options = B6_TEXT, ["A", "B", "C"]
                else:
                    letter = car_overlap(scene, cars, tid, j, at, t, ego_forward, target_forward, b)
                    text, options = D4_TEXT, ["A", "B"]
                if letter is None:
                    continue
                drawn = drawn or scene.box(tid, t)
                if drawn is None:
                    break
                yield row(id=question_id(task, VARIANT[task], seq.dataset, seq.group, seq.name, t, [ref], [tid], text),
                          seq=seq, split=split, t_us=t, task=task, variant=None, question=text, answer=letter,
                          metric="choice", truth=letter, options=options, frames=frames, window_us=WINDOW,
                          targets=[{"name": "A", "box": drawn}])


def car_overlap(scene: Scene, cars: LabelledCars, tid: int, j: int, at: int, t: int, ego_forward, target_forward, b):
    """D4 answer letter, or None when the car is neither clearly static nor clearly moving at constant velocity."""
    tr = cars.tracks[tid]
    fit = causal_velocity(tr["t"], tr["p"], t)
    if fit is None:
        return None
    ego_t = np.arange(t - 500000, t + 1, 50000, dtype=np.int64)
    ego_fit = causal_velocity(ego_t, np.array([scene.world_T_cam(int(x))[:3, 3] for x in ego_t]), t)
    if ego_fit is None:
        return None
    pose = scene.world_T_cam(t)
    current = tr["p"][j] + fit[0] * ((t - at) / 1e6)
    centre = (np.linalg.inv(pose) @ np.r_[current, 1])[:3]
    velocity = pose[:3, :3].T @ fit[0]
    ego_velocity = pose[:3, :3].T @ ego_fit[0]
    speed = np.linalg.norm(fit[0])
    if D4_NOISE < speed < D4_MOVING:
        return None
    recent, times = cars.recent_speeds(tid, t)
    if len(recent) < 4 or max(times) - min(times) < 300000 or not (
            all(x <= D4_NOISE for x in recent) if speed <= D4_NOISE else all(x >= D4_MOVING for x in recent)):
        return None
    if speed <= D4_NOISE:
        velocity[:] = 0
    if fit[1] > max(.25, .5 * D4_MOVING):
        return None
    yes = will_overlap(ego_forward, ego_velocity[[0, 2]], centre[[0, 2]], target_forward, velocity[[0, 2]],
                       [float(b[k]) for k in ("l", "w", "h")])
    return "A" if yes else "B"


def questions(seq: Sequence, split: str, tasks=TASKS["m3ed"]):
    labels = seq.dir / "labels"
    if not (labels / "boxes3d.npy").exists() or not (seq.dir / "events_ds2.h5").exists():
        return
    scene = Scene(seq)
    if {"B8", "B12", "B13", "C2"} & set(tasks):
        yield from motion_questions(seq, scene, split, tasks)
    if "D2" in tasks and (labels / "ego.npy").exists():
        yield from path_questions(seq, scene, split)
    if {"B6", "D4"} & set(tasks):
        yield from car_questions(seq, scene, split, tasks)

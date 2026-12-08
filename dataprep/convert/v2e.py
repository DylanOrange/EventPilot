"""Prepare nuScenes and Argoverse 2 front-camera scenes and simulate 640x360 event streams with v2e."""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import cv2
import numpy as np

from .common import EventWriter, link_or_copy, write_json

W, H = 640, 360
MAX_STEP_US = 2_500
DARK_CURRENT = 20.0
CALIBRATION = "event rates matched to DSEC, M3ED and PEOD"  # recorded in meta.json and events.h5 of each simulated scene
NUSCENES_TABLES = ("scene", "sample", "sample_data", "sensor", "calibrated_sensor", "ego_pose")


def official_splits() -> dict[str, set]:
    """nuScenes train/val scene names, read from the devkit's ``splits.py`` without importing the devkit."""
    spec = importlib.util.find_spec("nuscenes")
    if spec is None or spec.origin is None:
        raise ModuleNotFoundError("nuscenes-devkit is required for nuScenes splits (pip install nuscenes-devkit)")
    path = Path(spec.origin).parent / "utils" / "splits.py"
    lists = {}
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.List):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    try:
                        lists[target.id] = ast.literal_eval(node.value)
                    except (ValueError, TypeError):
                        pass
    val = set(lists["val"])
    train = set(lists.get("train", lists.get("train_detect", []) + lists.get("train_track", [])))
    assert len(val) == 150 and len(train) == 700 and not (train & val)
    return {"train": train, "val": val}


def prepare_nuscenes(raw: Path, out: Path, split: str, names: set | None = None) -> Path:
    t = {n: json.load(open(raw / "v1.0-trainval" / f"{n}.json")) for n in NUSCENES_TABLES}
    scenes = {s["token"]: s for s in t["scene"]}
    sample_scene = {s["token"]: s["scene_token"] for s in t["sample"]}
    sensors = {s["token"]: s["channel"] for s in t["sensor"]}
    calibs = {c["token"]: c for c in t["calibrated_sensor"]}
    poses = {p["token"]: p for p in t["ego_pose"]}
    names = names if names is not None else official_splits()[split]
    grouped: dict[str, list] = {}
    for sd in t["sample_data"]:
        cal = calibs[sd["calibrated_sensor_token"]]
        if sensors[cal["sensor_token"]] != "CAM_FRONT":
            continue
        tok = sample_scene[sd["sample_token"]]
        if scenes[tok]["name"] in names:
            grouped.setdefault(tok, []).append(sd)
    path = out / "nuscenes" / f"manifest_{split}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as handle:
        for tok, frames in sorted(grouped.items(), key=lambda kv: scenes[kv[0]]["name"]):
            frames.sort(key=lambda s: s["timestamp"])
            cal = calibs[frames[0]["calibrated_sensor_token"]]
            handle.write(json.dumps({
                "scene": scenes[tok]["name"], "scene_token": tok, "description": scenes[tok]["description"],
                "night": "night" in scenes[tok]["description"].lower(),
                "frames_present": all((raw / f["filename"]).exists() for f in frames),
                "intrinsic": cal["camera_intrinsic"], "cam_translation": cal["translation"], "cam_rotation": cal["rotation"],
                "frames": [{"t": f["timestamp"], "file": f["filename"], "sd": f["token"], "sample": f["sample_token"],
                            "key": f["is_key_frame"], "pos": poses[f["ego_pose_token"]]["translation"],
                            "rot": poses[f["ego_pose_token"]]["rotation"]} for f in frames]}) + "\n")
    return path


def prepare_av2(raw: Path, out: Path, split: str) -> Path:
    import pandas as pd
    path = out / "av2" / f"manifest_{split}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as handle:
        for log in sorted(p for p in (raw / split).iterdir() if p.is_dir()):
            files = sorted((log / "sensors" / "cameras" / "ring_front_center").glob("*.jpg"), key=lambda f: int(f.stem))
            if len(files) < 20:
                continue
            t_ns = np.array([int(f.stem) for f in files], np.int64)
            poses = pd.read_feather(log / "city_SE3_egovehicle.feather").sort_values("timestamp_ns")
            intr = pd.read_feather(log / "calibration" / "intrinsics.feather").set_index("sensor_name").loc["ring_front_center"]
            extr = pd.read_feather(log / "calibration" / "egovehicle_SE3_sensor.feather").set_index("sensor_name").loc["ring_front_center"]
            pt = poses["timestamp_ns"].to_numpy(np.int64)
            pos = np.stack([np.interp(t_ns, pt, poses[c].to_numpy()) for c in ("tx_m", "ty_m", "tz_m")], 1)
            rot = poses[["qw", "qx", "qy", "qz"]].to_numpy()[np.clip(np.searchsorted(pt, t_ns), 0, len(pt) - 1)]
            keys = set()
            if (log / "annotations.feather").exists():
                for a in np.unique(pd.read_feather(log / "annotations.feather", columns=["timestamp_ns"])["timestamp_ns"].to_numpy(np.int64)):
                    k = int(np.argmin(np.abs(t_ns - a)))
                    if abs(t_ns[k] - a) <= 30_000_000:
                        keys.add((k, int(a)))
            key_of = dict(keys)
            w, h = int(intr["width_px"]), int(intr["height_px"])
            band = int(round(w * 9 / 16))
            y0 = int(np.clip(round(float(intr["cy_px"]) - band / 2), 0, h - band))
            mid = cv2.imread(str(files[len(files) // 2]), cv2.IMREAD_GRAYSCALE)
            k_mat = [[float(intr["fx_px"]), 0.0, float(intr["cx_px"])], [0.0, float(intr["fy_px"]), float(intr["cy_px"])],
                     [0.0, 0.0, 1.0]]
            handle.write(json.dumps({
                "scene": log.name, "scene_token": log.name, "description": "", "night": float(mid[y0:y0 + band].mean()) < 50,
                "frames_present": True, "intrinsic": k_mat,
                "cam_translation": [float(extr[c]) for c in ("tx_m", "ty_m", "tz_m")],
                "cam_rotation": [float(extr[c]) for c in ("qw", "qx", "qy", "qz")],
                "rgb_size": [w, h], "crop": [0, y0, w, y0 + band],
                "frames": [{"t": int(t // 1000), "file": str(f.relative_to(raw)), "sd": "", "sample": str(key_of.get(k, "")),
                            "key": k in key_of, "pos": pos[k].tolist(), "rot": rot[k].tolist()}
                           for k, (t, f) in enumerate(zip(t_ns, files))]}) + "\n")
    return path


def yaw_of(q) -> float:
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def crop_of(rec: dict) -> list[int]:
    return rec.get("crop") or [0, 0, *rec.get("rgb_size", [1600, 900])]


def write_scene(rec: dict, dataset: str, raw: Path, dst: Path) -> None:
    """Frames, timestamps, calibration, ego motion and keyframes of one scene (everything but the events)."""
    (dst / "rgb").mkdir(parents=True, exist_ok=True)
    (dst / "labels").mkdir(exist_ok=True)
    frames = rec["frames"]
    times = np.array([f["t"] for f in frames], np.int64)
    for k, f in enumerate(frames):
        if not (dst / "rgb" / f"{k:06d}.jpg").exists():
            link_or_copy(raw / f["file"], dst / "rgb" / f"{k:06d}.jpg")
    np.savetxt(dst / "rgb_timestamps.txt", times, fmt="%d")
    x0, y0, x1, y1 = crop_of(rec)
    k_rgb = np.array(rec["intrinsic"], np.float64)
    s = np.diag([W / (x1 - x0), H / (y1 - y0), 1.0]) @ np.array([[1.0, 0, -x0], [0, 1.0, -y0], [0, 0, 1.0]])
    calib = {"event_size": [W, H], "rgb_size": rec.get("rgb_size", [1600, 900])}
    if "crop" in rec:
        calib["rgb_crop"] = [x0, y0, x1, y1]
        notes = f"Events simulated from the same front-camera frames (cropped to rgb_crop, resized); ego pose is the {dataset} global/city frame."
    else:
        notes = "Events simulated from the same CAM_FRONT frames, resized; ego pose is the nuScenes global frame."
    calib.update({"alignment": "pixel", "rgb_to_event": s.tolist(), "event_to_rgb": np.linalg.inv(s).tolist(),
                  "K_rgb": k_rgb.tolist(), "K_event": (s @ k_rgb).tolist(),
                  "cam_to_ego_translation": rec["cam_translation"], "cam_to_ego_rotation_wxyz": rec["cam_rotation"],
                  "notes": notes})
    (dst / "calib.json").write_text(json.dumps(calib, indent=2))
    pos = np.array([f["pos"] for f in frames], np.float64)
    speed = np.linalg.norm(np.gradient(pos[:, :2], axis=0), axis=1) / np.maximum(np.gradient(times / 1e6), 1e-3)
    ego = np.zeros(len(frames), dtype=[("t", "u8"), ("x", "f8"), ("y", "f8"), ("z", "f8"), ("qw", "f8"), ("qx", "f8"),
                                       ("qy", "f8"), ("qz", "f8"), ("yaw", "f8"), ("speed", "f4")])
    ego["t"], ego["x"], ego["y"], ego["z"] = times, pos[:, 0], pos[:, 1], pos[:, 2]
    for i, c in enumerate(("qw", "qx", "qy", "qz")):
        ego[c] = [f["rot"][i] for f in frames]
    ego["yaw"], ego["speed"] = np.unwrap([yaw_of(f["rot"]) for f in frames]), speed
    np.save(dst / "labels" / "ego.npy", ego)
    (dst / "labels" / "annotations_ref.json").write_text(json.dumps(
        [{"index": k, "t": f["t"], "sample_token": f["sample"], "sample_data_token": f["sd"]} for k, f in enumerate(frames) if f["key"]]))
    write_json(dst / "meta.json", {
        "source": f"v2e_{dataset}", "sequence": rec["scene"], "duration_s": (int(times[-1]) - int(times[0])) / 1e6,
        "conditions": ["night"] if rec["night"] else ["normal"], "is_simulated": True,
        "license": "nuScenes terms of use" if dataset == "nuscenes" else "Argoverse 2 terms of use",
        "description": rec["description"], "simulator": simulator_config(rec)})


def draw(seed_text: str, night: bool) -> dict:
    """The sensor parameters of one scene, drawn with a generator seeded by the scene token."""
    rng = np.random.default_rng(int(hashlib.sha256(seed_text.encode()).hexdigest()[:8], 16))
    thr = math.exp(rng.uniform(math.log(0.06), math.log(0.09))) if night else math.exp(rng.uniform(math.log(0.05), math.log(0.07)))
    ratio = rng.uniform(0.9, 1.1)
    if night:
        cutoff = math.exp(rng.uniform(math.log(25), math.log(40)))
    else:
        cutoff = 0.0 if rng.random() < 0.5 else math.exp(rng.uniform(math.log(50), math.log(100)))
    return {"pos_thres": round(thr * math.sqrt(ratio), 4), "neg_thres": round(thr / math.sqrt(ratio), 4),
            "sigma_thres": round(rng.uniform(0.02, 0.04), 4), "cutoff_hz": round(cutoff, 1),
            "leak_rate_hz": round(math.exp(rng.uniform(math.log(0.1), math.log(0.5))), 3),
            "shot_noise_rate_hz": round(rng.uniform(1.0, 2.0) if night else rng.uniform(0.5, 1.0), 3),
            "refractory_period_s": 0.0, "photoreceptor_noise": False,
            "denoise_h": float(rng.choice([5, 10])) if night else 0.0}


def seed_of(token: str) -> int:
    return int(hashlib.sha256(token.encode()).hexdigest()[8:16], 16) % (2 ** 31)


def simulator_config(rec: dict) -> dict:
    return {"simulator": "v2e", "calibration": CALIBRATION, **draw(rec["scene_token"], rec["night"]),
            "interpolation": f"SuperSloMo adaptive, step <= {MAX_STEP_US} us, grayscale {W}x{H} INTER_AREA",
            "exposure_compensation": "causal, previous 2 s median log intensity",
            "dark_current_dn": DARK_CURRENT, "seed": seed_of(rec["scene_token"])}


def compensate_exposure_causal(ims, times, window_us=2_000_000):
    logs = [np.log(im.astype(np.float32) + 1.0) for im in ims]
    med = np.array([np.median(lg) for lg in logs])
    out = []
    for k, (lg, m) in enumerate(zip(logs, med)):
        trend = float(np.median(med[(times >= times[k] - window_us) & (times <= times[k])]))
        out.append(np.clip(np.exp(lg - m + trend) - 1.0, 0, 255).round().astype(np.uint8))
    return out


def stream_adaptive(frames, times, interp):
    """Real frames at their times, with ceil(dt / MAX_STEP_US) - 1 interpolated frames in between."""
    yield int(times[0]), frames[0]
    for j in range(1, len(times)):
        dt = int(times[j] - times[j - 1])
        factor = max(1, math.ceil(dt / MAX_STEP_US))
        if factor > 1:
            for alpha, im in interp.between(frames[j - 1], frames[j], factor):
                yield int(round(int(times[j - 1]) + alpha * dt)), im
        yield int(times[j]), frames[j]


class Interpolator:
    """SuperSloMo frame interpolation of v2e on 640x360 grayscale frames (GPU)."""

    def __init__(self, checkpoint: Path, width: int = W, height: int = H) -> None:
        import atexit
        from v2ecore.slomo import SuperSloMo
        self.width, self.height = width, height
        self.pw, self.ph = ((width + 31) // 32) * 32, ((height + 31) // 32) * 32
        loader = SuperSloMo(str(checkpoint), False, 8, preview=False, vid_orig=None, vid_slomo=None)
        atexit.unregister(loader.cleanup)
        self.flow, self.warp, self.net = loader._SuperSloMo__model((self.pw, self.ph))
        self.flow.eval()
        self.net.eval()

    def between(self, a, b, factor):
        import torch
        import torch.nn.functional as F
        with torch.inference_mode():
            def tensor(im):
                x = torch.from_numpy(im.copy()).float()[None, None].cuda() / 255 - .428
                return F.pad(x, (0, self.pw - self.width, 0, self.ph - self.height), mode="replicate")
            i0, i1 = tensor(a), tensor(b)
            flow = self.flow(torch.cat((i0, i1), 1))
            f01, f10 = flow[:, :2], flow[:, 2:]
            for k in range(1, factor):
                t = k / factor
                temp = -t * (1 - t)
                ft0, ft1 = temp * f01 + t * t * f10, (1 - t) ** 2 * f01 + temp * f10
                g0, g1 = self.warp(i0, ft0), self.warp(i1, ft1)
                out = self.net(torch.cat((i0, i1, f01, f10, ft1, ft0, g1, g0), 1))
                vis = torch.sigmoid(out[:, 4:5])
                p0, p1 = self.warp(i0, ft0 + out[:, :2]), self.warp(i1, ft1 + out[:, 2:4])
                image = ((1 - t) * vis * p0 + t * (1 - vis) * p1) / ((1 - t) * vis + t * (1 - vis))
                yield t, ((image[0, 0, :self.height, :self.width] + .428) * 255).clamp(0, 255).byte().cpu().numpy()


def quantized(raw, start: int, previous: int, now: int) -> dict:
    """Emulator events (seconds since the first frame) -> microseconds in (previous, now]."""
    if raw is None or len(raw) == 0:
        return {k: np.empty(0, dt) for k, dt in (("x", "u2"), ("y", "u2"), ("t", "i8"), ("p", "u1"))}
    raw = raw[np.argsort(raw[:, 0], kind="stable")]
    ts = np.clip(np.rint(raw[:, 0].astype(np.float64) * 1e6).astype(np.int64) + start, previous + 1, now)
    return dict(x=raw[:, 1].astype("u2"), y=raw[:, 2].astype("u2"), t=ts, p=(raw[:, 3] > 0).astype("u1"))


def simulate(rec: dict, dataset: str, raw: Path, dst: Path, interp: Interpolator) -> int:
    """Write ``events.h5`` of one scene; returns the number of events."""
    from v2ecore.emulator import EventEmulator
    params = draw(rec["scene_token"], rec["night"])
    times = np.array([f["t"] for f in rec["frames"]], np.int64)
    x0, y0, x1, y1 = crop_of(rec)
    ims = [cv2.resize(cv2.imread(str(raw / f["file"]), cv2.IMREAD_GRAYSCALE)[y0:y1, x0:x1], (W, H),
                      interpolation=cv2.INTER_AREA) for f in rec["frames"]]
    ims = compensate_exposure_causal(ims, times)
    if params["denoise_h"]:
        ims = [cv2.fastNlMeansDenoising(im, None, h=params["denoise_h"], templateWindowSize=7, searchWindowSize=21)
               for im in ims]
    em = EventEmulator(**{k: v for k, v in params.items() if k != "denoise_h"}, seed=seed_of(rec["scene_token"]),
                       device="cuda", output_width=W, output_height=H)
    start = int(times[0])
    tmp = dst / "events.h5.tmp"
    tmp.unlink(missing_ok=True)
    writer = EventWriter(tmp, W, H, start, f"v2e_{dataset}", simulator=json.dumps(simulator_config(rec)), is_simulated=True)
    prev = start
    for now, im in stream_adaptive(ims, times, interp):
        im = (im.astype(np.float32) + DARK_CURRENT) * (255.0 / (255.0 + DARK_CURRENT))
        writer.append(quantized(em.generate_events(im, (now - start) / 1e6), start, prev, now))
        prev = now
    n = writer.count
    writer.close(base=start, end=int(times[-1]))
    tmp.rename(dst / "events.h5")
    return n


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=("prepare", "scene-files", "simulate"))
    p.add_argument("--dataset", required=True, choices=("nuscenes", "av2"))
    p.add_argument("--raw", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--split", required=True, choices=("train", "val"))
    p.add_argument("--slomo", type=Path, help="SuperSloMo39.ckpt (simulate)")
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=1)
    a = p.parse_args()
    if a.step == "simulate" and a.slomo is None:
        p.error("--slomo <SuperSloMo39.ckpt> is required for simulate")
    if a.step == "prepare":
        path = prepare_av2(a.raw, a.out, a.split) if a.dataset == "av2" else prepare_nuscenes(a.raw, a.out, a.split)
        print("manifest", path)
        return
    recs = [json.loads(line) for line in open(a.out / a.dataset / f"manifest_{a.split}.jsonl")]
    recs = [r for r in recs if r["frames_present"]][a.worker::a.num_workers]
    interp = Interpolator(a.slomo) if a.step == "simulate" else None
    for rec in recs:
        dst = a.out / a.dataset / a.split / rec["scene"]
        if a.step == "scene-files":
            write_scene(rec, a.dataset, a.raw, dst)
        else:
            print(rec["scene"], simulate(rec, a.dataset, a.raw, dst, interp), flush=True)


if __name__ == "__main__":
    main()

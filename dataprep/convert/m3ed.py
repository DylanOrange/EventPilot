"""Convert M3ED car sequences into linked events, undistorted RGB frames, ego poses, and RGB-to-event calibration."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

from .common import downsample, write_json

TEST_ROUTES = ("rittenhouse",)
FRAMES_PER_JOB = 200


def split_of(seq: str) -> str:
    return "test" if any(r in seq for r in TEST_ROUTES) else "train"


def _distort(xn: np.ndarray, d: np.ndarray) -> np.ndarray:
    k1, k2, p1, p2 = d
    x, y = xn[:, 0], xn[:, 1]
    r2 = x * x + y * y
    radial = 1 + k1 * r2 + k2 * r2 * r2
    xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return np.stack([xd, yd], 1)


def rgb_to_event_homography(f: h5py.File) -> tuple[np.ndarray, float]:
    """Fit RGB pixel -> event pixel (points at infinity); returns H and the RMS error in event pixels."""
    def cam(name):
        g = f[name + "/calib"]
        fx, fy, cx, cy = g["intrinsics"][:]
        return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]]), g["distortion_coeffs"][:], g["T_to_prophesee_left"][:]
    k_r, _, t_r = cam("ovc/rgb")
    k_e, d_e, _ = cam("prophesee/left")
    w, h = (int(v) for v in f["ovc/rgb/calib/resolution"][:])
    u, v = np.meshgrid(np.linspace(0, w - 1, 40), np.linspace(0, h - 1, 26))
    px = np.stack([u.ravel(), v.ravel()], 1)
    xn = (px - k_r[:2, 2]) / np.diag(k_r)[:2]                      # the RGB frames are stored undistorted
    rays = np.c_[xn, np.ones(len(xn))] @ t_r[:3, :3].T            # direction in the event camera frame
    keep = rays[:, 2] > 0.1
    ev = _distort(rays[keep, :2] / rays[keep, 2:3], d_e) * np.diag(k_e)[:2] + k_e[:2, 2]
    src = px[keep]
    a = []
    for (x, y), (xp, yp) in zip(src, ev):
        a.append([x, y, 1, 0, 0, 0, -xp * x, -xp * y, -xp])
        a.append([0, 0, 0, x, y, 1, -yp * x, -yp * y, -yp])
    hom = np.linalg.svd(np.asarray(a))[2][-1].reshape(3, 3)
    hom = hom / hom[2, 2]
    proj = np.c_[src, np.ones(len(src))] @ hom.T
    err = np.linalg.norm(proj[:, :2] / proj[:, 2:3] - ev, axis=1)
    return hom, float(np.sqrt(np.mean(err ** 2)))


def ego_from_pose(pose_path: Path) -> np.ndarray:
    with h5py.File(pose_path, "r") as f:
        ts = f["ts"][:].astype(np.int64)
        cn_t_c0 = f["Cn_T_C0"][:]
    c0_t_cn = np.linalg.inv(cn_t_c0)
    pos = c0_t_cn[:, :3, 3]
    fwd = c0_t_cn[:, :3, 2]                                        # camera z axis in the first camera frame
    yaw = np.arctan2(fwd[:, 0], fwd[:, 2])                         # heading on the x-z ground plane
    dt = np.gradient(ts / 1e6)
    speed = np.linalg.norm(np.gradient(pos, axis=0), axis=1) / np.maximum(dt, 1e-3)
    ego = np.zeros(len(ts), dtype=[("t", "u8"), ("x", "f8"), ("y", "f8"), ("z", "f8"), ("yaw", "f8"), ("speed", "f4")])
    ego["t"], ego["x"], ego["y"], ego["z"], ego["yaw"], ego["speed"] = ts, pos[:, 0], pos[:, 1], pos[:, 2], yaw, speed
    return ego


def write_frames(job) -> int:
    """Undistort and write frames lo..hi-1 of one sequence."""
    import cv2
    cv2.setNumThreads(1)  # the process pool owns the parallelism
    data_path, out_dir, lo, hi = job
    with h5py.File(data_path, "r") as f:
        rgb, g = f["ovc/rgb/data"], f["ovc/rgb/calib"]
        fx, fy, cx, cy = g["intrinsics"][:]
        k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
        w, h = (int(v) for v in g["resolution"][:])
        m1, m2 = cv2.initUndistortRectifyMap(k, g["distortion_coeffs"][:], None, k, (w, h), cv2.CV_32FC1)
        for i in range(lo, hi):
            frame = cv2.cvtColor(rgb[i], cv2.COLOR_BGR2RGB)  # the OVC array stores BGR
            Image.fromarray(cv2.remap(frame, m1, m2, cv2.INTER_LINEAR)).save(Path(out_dir) / f"{i:06d}.png",
                                                                             compress_level=1)
    return hi - lo


def convert(raw: Path, out: Path, seq: str, pool: ProcessPoolExecutor) -> dict:
    src = raw / seq
    data_path = (src / f"{seq}_data.h5").resolve()
    dst = out / "m3ed" / split_of(seq) / seq
    (dst / "rgb").mkdir(parents=True, exist_ok=True)
    (dst / "labels").mkdir(exist_ok=True)
    with h5py.File(data_path, "r") as f:
        n_events = len(f["prophesee/left/t"])
        ms = f["prophesee/left/ms_map_idx"][:]
        t_last = int(f["prophesee/left/t"][-1])
        rgb_ts = f["ovc/ts"][:].astype(np.int64)
        hom, rms = rgb_to_event_homography(f)
        event_intrinsics = f["prophesee/left/calib/intrinsics"][:]
    with h5py.File(dst / "events.h5", "w") as e:
        g = e.create_group("events")
        for k in ("x", "y", "t", "p"):
            g[k] = h5py.ExternalLink(str(data_path), f"/prophesee/left/{k}")
        e.create_dataset("ms_to_idx", data=ms.astype(np.uint64))
        e.attrs.update({"t_offset": 0, "height": 720, "width": 1280, "source": "m3ed", "is_simulated": False,
                        "simulator": "", "note": "x/y/t/p are external links into the M3ED data.h5; p is int8 0/1"})
    downsample(dst / "events.h5")
    np.savetxt(dst / "rgb_timestamps.txt", rgb_ts, fmt="%d")
    jobs = [(data_path, dst / "rgb", i, min(i + FRAMES_PER_JOB, len(rgb_ts))) for i in range(0, len(rgb_ts), FRAMES_PER_JOB)]
    written = sum(pool.map(write_frames, jobs))
    ego = ego_from_pose(src / f"{seq}_pose_gt.h5")
    np.save(dst / "labels" / "ego.npy", ego)
    (dst / "calib.json").write_text(json.dumps({
        "event_size": [1280, 720], "rgb_size": [1280, 800], "alignment": "none",
        "event_to_rgb": np.linalg.inv(hom).tolist(), "rgb_to_event": hom.tolist(), "rgb_to_event_rms_px": rms,
        "notes": "Homography for points at infinity (RGB is 8 cm from the event camera) from undistorted RGB "
                 "to raw (distorted) event pixels. Ego frame = left Prophesee camera: x right, y down, z forward.",
        "event_intrinsics": event_intrinsics.tolist()}, indent=2))
    night = "night" in seq
    meta = {"source": "m3ed", "split": split_of(seq), "sequence": seq, "duration_s": t_last / 1e6,
            "conditions": ["night"] + (["low_light"] if "darker" in seq else []) if night else ["normal"],
            "license": "M3ED (CC BY-SA 4.0)", "origin": str(src), "n_events": n_events, "n_rgb": len(rgb_ts),
            "n_pose": len(ego)}
    write_json(dst / "meta.json", meta)
    return {**meta, "rgb_written": written, "rgb_to_event_rms_px": round(rms, 2)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", required=True, type=Path, help="folder with one sub-folder per M3ED sequence")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--sequences", nargs="*", help="default: every car_urban_* sequence under --raw")
    p.add_argument("--workers", type=int, default=32)
    a = p.parse_args()
    seqs = a.sequences or sorted(d.name for d in a.raw.iterdir() if d.name.startswith("car_urban"))
    with ProcessPoolExecutor(a.workers) as pool:
        for seq in seqs:
            print(json.dumps(convert(a.raw, a.out, seq, pool)), flush=True)


if __name__ == "__main__":
    main()

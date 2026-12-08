"""Convert EvTTC sequences into linked events, undistorted RGB frames, TTC/box/ego labels, and calibration."""

from __future__ import annotations

import argparse
import io
import json
import tarfile
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import cv2
import h5py
import numpy as np
from PIL import Image

from .common import downsample, write_json

EVENT = "prophesee/event_cam_left"
RGB = "blackflys/left"
CHUNK = 5_000_000
FRAMES_PER_JOB = 80
BOX_DTYPE = [("t", "<u8"), ("x0", "<f4"), ("y0", "<f4"), ("x1", "<f4"), ("y1", "<f4"), ("class", "U64"),
             ("source_group", "<i8"), ("rgb_index", "<i8")]


def intrinsics(g) -> np.ndarray:
    fx, fy, cx, cy = g["intrinsics"][:]
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=float)


def calibration(f: h5py.File) -> dict:
    b, e = f[RGB + "/calib"], f[EVENT + "/calib"]
    k, ke = intrinsics(b), intrinsics(e)
    d, de = b["distortion_coeffs"][:], e["distortion_coeffs"][:]
    # The older files use the name T_to_left_bfs for the same RGB -> event transform.
    key = "T_bfs_to_prophesee" if "T_bfs_to_prophesee" in e else "T_to_left_bfs"
    t = e[key][:]
    w, h = map(int, b["resolution"][:])
    ew, eh = map(int, e["resolution"][:])
    uv = np.stack(np.meshgrid(np.linspace(0, w - 1, 60), np.linspace(0, h - 1, 40)), -1).reshape(-1, 2)
    rays = np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(k).T @ t[:3, :3].T
    mapped = cv2.projectPoints(rays, np.zeros(3), np.zeros(3), ke, de)[0][:, 0]
    valid = (mapped[:, 0] >= 0) & (mapped[:, 0] < ew) & (mapped[:, 1] >= 0) & (mapped[:, 1] < eh) & (rays[:, 2] > 0)
    hom, _ = cv2.findHomography(uv[valid], mapped[valid], method=0)
    err = np.linalg.norm(cv2.perspectiveTransform(uv[None], hom)[0] - mapped, axis=1)
    return {"event_size": [ew, eh], "rgb_size": [w, h], "alignment": "none",
            "rgb_to_event": hom.tolist(), "event_to_rgb": np.linalg.inv(hom).tolist(),
            "rgb_K": k.tolist(), "rgb_distortion_original": d.tolist(),
            "event_K": ke.tolist(), "event_distortion": de.tolist(), "T_bfs_to_prophesee": t.tolist(),
            "source_extrinsic_key": key,
            "homography_rms_event_px": float(np.sqrt(np.mean(err[valid] ** 2))),
            "homography_full_rgb_rms_event_px": float(np.sqrt(np.mean(err ** 2))),
            "homography_max_event_px": float(err[valid].max()),
            "notes": "RGB undistorted at original 1920x1200 with original K. H fitted at infinity in joint FOV; raw "
                     "event radial distortion is nonlinear, and 4cm translation is ignored."}


def geodetic_to_enu(position: np.ndarray) -> np.ndarray:
    """WGS84 latitude/longitude (degrees) and ellipsoid altitude (m) -> local ENU around the first sample."""
    lat, lon, alt = position.T
    la, lo = np.deg2rad(lat), np.deg2rad(lon)
    a, e2 = 6378137., 6.6943799901413165e-3
    n = a / np.sqrt(1 - e2 * np.sin(la) ** 2)
    xyz = np.stack([(n + alt) * np.cos(la) * np.cos(lo), (n + alt) * np.cos(la) * np.sin(lo),
                    (n * (1 - e2) + alt) * np.sin(la)], 1)
    sl, cl, so, co = np.sin(la[0]), np.cos(la[0]), np.sin(lo[0]), np.cos(lo[0])
    r = np.array([[-so, co, 0], [-sl * co, -sl * so, cl], [cl * co, cl * so, sl]])
    return (xyz - xyz[0]) @ r.T


def ego_labels(f: h5py.File, dst: Path) -> None:
    g = f["integratedNavigation/data"]
    ts, pos, vel, att = g["ts"][:], g["position"][:], g["velocity"][:], g["attitude"][:]
    np.savez_compressed(dst / "navigation_source.npz", t=ts, position=pos, velocity=vel, attitude=att)
    keep = ts >= 0
    ts, pos, vel, att = ts[keep], pos[keep], vel[keep], att[keep]
    xyz = geodetic_to_enu(pos)
    names = ["x", "y", "z", "yaw", "speed", "lat", "lon", "alt", "heading"]
    ego = np.zeros(len(ts), dtype=[("t", "<u8")] + [(k, "<f8") for k in names])
    ego["t"] = ts
    for i, k in enumerate(["x", "y", "z"]):
        ego[k] = xyz[:, i]
    ego["yaw"] = (np.pi / 2 - np.deg2rad(att[:, 2]) + np.pi) % (2 * np.pi) - np.pi
    ego["speed"] = np.linalg.norm(vel, axis=1)
    for i, k in enumerate(["lat", "lon", "alt"]):
        ego[k] = pos[:, i]
    ego["heading"] = att[:, 2]
    np.save(dst / "ego.npy", ego)


def ttc_labels(path: Path, dst: Path) -> None:
    a = np.loadtxt(path, ndmin=2)
    assert a.shape[1] == 5
    ts = np.rint(a[:, 1] * 1e6).astype(np.int64)
    assert (ts >= 0).all() and np.all(np.diff(ts) >= 0)
    out = np.empty(len(a), dtype=[("t", "<u8"), ("source_index", "<i8"), ("ttc_s", "<f8"), ("distance_m", "<f8"),
                                  ("rel_speed_mps", "<f8")])
    out["t"], out["source_index"] = ts, a[:, 0].astype(np.int64)
    out["distance_m"], out["rel_speed_mps"], out["ttc_s"] = a[:, 2], a[:, 3], a[:, 4]
    np.save(dst / "ttc.npy", out)


def annotation_docs(path: Path):
    """(name, document) of every json annotation in a json file, a zip, or a tar of json files and zips."""
    if path.suffix == ".json":
        yield path.name, json.loads(path.read_text())
    elif zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            for n in z.namelist():
                if n.endswith(".json"):
                    yield n, json.loads(z.read(n))
    elif tarfile.is_tarfile(path):
        with tarfile.open(path) as z:
            for m in z:
                if not m.isfile():
                    continue
                if m.name.endswith(".json"):
                    yield m.name, json.load(z.extractfile(m))
                elif m.name.endswith(".zip"):
                    with zipfile.ZipFile(io.BytesIO(z.extractfile(m).read())) as inner:
                        for n in inner.namelist():
                            if n.endswith(".json"):
                                yield m.name + "/" + n, json.loads(inner.read(n))


def box_labels(sources: list[Path], ts: np.ndarray, cal: dict, dst: Path) -> None:
    k, d = np.array(cal["rgb_K"]), np.array(cal["rgb_distortion_original"])
    records = []
    for source in sources:
        for _, doc in annotation_docs(source):
            info = doc["info"]
            if "right" in info.get("folder", "").split("/"):
                continue
            idx = int(Path(info["name"]).stem)
            assert 0 <= idx < len(ts) and [info["width"], info["height"]] == cal["rgb_size"]
            for obj in doc["objects"]:
                if obj["category"] == "__background__":
                    continue
                poly = np.asarray(obj["segmentation"], float).reshape(-1, 2)
                if len(poly) < 3:
                    continue
                # Densify the edges so the extremes survive the nonlinear undistortion.
                pts = np.concatenate([a[None] + np.linspace(0, 1, 9)[:, None] * (b - a)
                                      for a, b in zip(poly, np.roll(poly, -1, axis=0))])
                q = cv2.undistortPoints(pts[:, None], k, d, P=k)[:, 0]
                assert ts[idx] >= 0, "annotation on a frame before the official zero"
                records.append((int(ts[idx]), *q.min(0), *q.max(0), obj["category"], int(obj.get("group", -1)), idx))
    boxes = np.array(records, dtype=BOX_DTYPE)
    boxes.sort(order="t")
    np.save(dst / "boxes2d.npy", boxes)


def frame_chunk(job) -> None:
    raw, out, start, end, cal = job
    cv2.setNumThreads(1)
    k, d, size = np.array(cal["rgb_K"]), np.array(cal["rgb_distortion_original"]), tuple(cal["rgb_size"])
    maps = cv2.initUndistortRectifyMap(k, d, None, k, size, cv2.CV_32FC1)
    with h5py.File(raw) as f:
        for i in range(start, end):
            img = cv2.remap(f[RGB + "/data"][i], *maps, cv2.INTER_LINEAR)[:, :, ::-1]  # stored BGR
            Image.fromarray(img).save(Path(out) / "rgb" / f"{i:06d}.png", compress_level=1)


def component(raw: Path, seq: str, name: str) -> list[Path]:
    return sorted(p for p in (raw / seq / name).glob("**/*") if p.is_file())


def convert(raw_root: Path, out: Path, seq: str) -> dict:
    cv2.setNumThreads(1)
    dst = out / "evttc" / "test" / seq
    (dst / "labels").mkdir(parents=True, exist_ok=True)
    (dst / "rgb").mkdir(exist_ok=True)
    (raw,), (ttc,) = component(raw_root, seq, "hdf5"), component(raw_root, seq, "gt-ttc")
    raw = raw.resolve()
    with h5py.File(raw) as f:
        cal = calibration(f)
        assert cal["event_size"] == [1280, 720]
        write_json(dst / "calib.json", cal)
        t = f[EVENT + "/t"][:]
        assert t[0] >= 0 and np.all(t[1:] >= t[:-1])
        n = len(t)
        with h5py.File(dst / "events.h5", "w") as o:
            g = o.create_group("events")
            for key in ("x", "y", "t"):
                g[key] = h5py.ExternalLink(str(raw), EVENT + "/" + key)
            p = g.create_dataset("p", (n,), dtype="u1", chunks=(min(n, 1_000_000),), compression="lzf")
            for start in range(0, n, CHUNK):
                stop = min(start + CHUNK, n)
                x, y, pol = (f[EVENT + "/" + k][start:stop] for k in ("x", "y", "p"))
                assert (x < 1280).all() and (y < 720).all() and ((pol == 0) | (pol == 1)).all()
                p[start:stop] = pol
            o.create_dataset("ms_to_idx", compression="lzf",
                             data=np.searchsorted(t, np.arange(int(t[-1]) // 1000 + 2, dtype=np.int64) * 1000).astype("u8"))
            o.attrs.update(t_offset=np.int64(0), width=1280, height=720, source="evttc", is_simulated=False,
                           simulator="", base_timestamp_s=float(f["base_timestamp/time"][0]))
        del t
        rgb_ts = f[RGB + "/ts"][:]
        assert (np.diff(rgb_ts) > 0).all()
        np.savetxt(dst / "rgb_timestamps.txt", rgb_ts, fmt="%d")
        ego_labels(f, dst / "labels")
        ttc_labels(ttc, dst / "labels")
        box_labels(component(raw_root, seq, "bbox-segmentation"), rgb_ts, cal, dst / "labels")
        base_timestamp = float(f["base_timestamp/time"][0])
    downsample(dst / "events.h5")
    jobs = [(raw, str(dst), s, min(s + FRAMES_PER_JOB, len(rgb_ts)), cal) for s in range(0, len(rgb_ts), FRAMES_PER_JOB)]
    with ThreadPoolExecutor(3) as ex:
        list(ex.map(frame_chunk, jobs))
    tokens = seq.split("-")
    speed = next(k for k in tokens if k in ("low", "medium", "high"))
    write_json(dst / "meta.json", {
        "source": "evttc", "split": "test", "sequence": seq, "scene": seq.split("-" + speed)[0], "speed_tier": speed,
        "overlap_percent": int(tokens[-1][:-1]) if tokens[-1].endswith("%") else None, "conditions": ["day"],
        "license": "BSD-3-Clause-Clear", "base_timestamp_s": base_timestamp})
    return {"sequence": seq, "events": n, "frames": len(rgb_ts)}


def run(job):
    return convert(*job)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", required=True, type=Path, help="folder with one sub-folder per EvTTC sequence")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--sequences", nargs="*")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    seqs = a.sequences or sorted(d.name for d in a.raw.iterdir() if (d / "hdf5").is_dir())
    with ProcessPoolExecutor(a.workers) as pool:
        for info in pool.map(run, [(a.raw, a.out, s) for s in seqs]):
            print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()

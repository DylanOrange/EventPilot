"""Extract the 34 DSEC sequences used by DSEC-3DOD and convert their 3D box annotations and calibration."""

from __future__ import annotations

import argparse
import json
import pickle
import shutil
import zipfile
from pathlib import Path

import numpy as np
import yaml

from .common import write_json

CHUNKS = Path(__file__).resolve().parents[1] / "data" / "convert_dsec3dod_chunks.json"
DTYPE = [("t", "u8"), ("track_id", "u4"), ("class_id", "u1"), ("x", "f4"), ("y", "f4"), ("z", "f4"), ("l", "f4"),
         ("w", "f4"), ("h", "f4"), ("yaw", "f4"), ("score", "f4"), ("source", "u1")]
CLASSES = {"Vehicle": 0, "Pedestrian": 1, "Cyclist": 2}
NAMES = {0: "Car", 1: "Pedestrian", 2: "Two-wheeler"}
GROUP = "train"  # all 34 sequences are DSEC train sequences
KEEP = ("events/left/events.h5", "events/left/rectify_map.h5", "images/left/rectified/", "images/timestamps.txt")


def chunk_table() -> list[dict]:
    return json.loads(CHUNKS.read_text())


def extract(zips: Path, out: Path) -> None:
    """Copy the files of the annotated sequences out of every DSEC zip under ``zips``, byte for byte."""
    wanted = {c["sequence"] for c in chunk_table()}
    for path in sorted(zips.rglob("*.zip")):
        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                parts = name.split("/")
                seq = next((p for p in parts if p in wanted), None)
                if seq is None or name.endswith("/"):
                    continue
                rest = "/".join(parts[parts.index(seq) + 1:])
                if not rest.startswith(KEEP):
                    continue
                dst = out / "dsec" / GROUP / seq / rest
                dst.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(name) as src, dst.open("wb") as f:
                    shutil.copyfileobj(src, f, 1 << 20)
        print("extracted", path.name, flush=True)


def calibration_files(calibration: Path, seq: str) -> tuple[dict, dict]:
    """``cam_to_cam.yaml`` and ``cam_to_lidar.yaml`` of a sequence, from the DSEC calibration zips."""
    for path in sorted(calibration.rglob("*.zip")):
        with zipfile.ZipFile(path) as archive:
            names = {n.rsplit("/", 1)[-1]: n for n in archive.namelist() if f"{seq}/calibration/" in n}
            if "cam_to_cam.yaml" in names:
                return (yaml.safe_load(archive.read(names["cam_to_cam.yaml"])),
                        yaml.safe_load(archive.read(names["cam_to_lidar.yaml"])))
    raise KeyError(f"no calibration for {seq}")


def camera_matrix(v) -> np.ndarray:
    return np.array([[v[0], 0, v[2]], [0, v[1], v[3]], [0, 0, 1.]])


def transforms(cam: dict, lidar: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """T_lidar_camRect0 (full rectification), the published variant without R_rect1, and T_camRect1_camRect0."""
    lidar_cam1 = np.array(lidar["T_lidar_camRect1"], np.float64)
    ex = cam["extrinsics"]
    r0, r1 = np.eye(4), np.eye(4)
    r0[:3, :3], r1[:3, :3] = np.array(ex["R_rect0"]), np.array(ex["R_rect1"])
    t10 = np.array(ex["T_10"])
    return lidar_cam1 @ r1 @ t10 @ np.linalg.inv(r0), lidar_cam1 @ t10 @ np.linalg.inv(r0), r1 @ t10 @ np.linalg.inv(r0)


def camera_boxes(ann: dict, t: int, lidar_to_cam0: np.ndarray, ids: dict, source: int) -> list[tuple]:
    """Boxes of one annotated frame in camRect0."""
    r = np.linalg.inv(lidar_to_cam0)
    out = []
    for index, box in enumerate(np.asarray(ann["gt_boxes_lidar"])):
        center = r[:3, :3] @ box[:3] + r[:3, 3]
        heading = r[:3, :3] @ np.array([np.cos(box[6]), np.sin(box[6]), 0.])
        out.append((t, ids[int(ann["obj_ids"][index])], CLASSES[str(ann["name"][index])], *center, *box[3:6],
                    np.arctan2(heading[0], heading[2]), 1., source))
    return out


def convert_labels(seq: str, chunks: list[dict], labels: Path, calibration: Path, out: Path) -> dict:
    cam, lidar = calibration_files(calibration, seq)
    lidar_to_cam0, published, t10 = transforms(cam, lidar)
    k0 = camera_matrix(cam["intrinsics"]["camRect0"]["camera_matrix"])
    k1 = camera_matrix(cam["intrinsics"]["camRect1"]["camera_matrix"])
    manual, interp, mapping, records, next_id = [], [], [], [], 0
    for chunk in sorted(chunks, key=lambda c: (c["t0"], c["chunk"])):
        name = chunk["chunk"]
        with (labels / name / f"{name}_fov_bbox_lidar_check.pkl").open("rb") as f:
            frames = pickle.load(f)
        with (labels / name / f"{name}_interpolate_fov_bbox_lidar_check.pkl").open("rb") as f:
            interpolated = pickle.load(f)
        ids = {}
        for frame in frames:
            for oid in frame["annos"]["obj_ids"]:
                if int(oid) not in ids:
                    ids[int(oid)], next_id = next_id, next_id + 1
        mapping.extend({"chunk": name, "source_obj_id": oid, "track_id": tid} for oid, tid in ids.items())
        records.append({**{k: chunk[k] for k in ("chunk", "official_split", "sequence", "condition", "t0", "t1",
                                                  "brightness")},
                        "our_split": GROUP, "manual_frames": len(frames),
                        "interpolated_frames": sum(len(f["annos"]) for f in interpolated),
                        "time_basis": "DSEC original absolute event clock, microseconds"})
        for i, frame in enumerate(frames):
            t = int(frame["time_stamp"])
            manual.extend(camera_boxes(frame["annos"], t, lidar_to_cam0, ids, 0))
            next_t = int(frames[i + 1]["time_stamp"]) if i + 1 < len(frames) else t
            for j, anchor in enumerate(interpolated[i]["annos"]):
                interp.extend(camera_boxes(anchor, t + int(round((next_t - t) * j / 10)), lidar_to_cam0, ids, 2))
    manual, interp = np.array(manual, dtype=DTYPE), np.array(interp, dtype=DTYPE)
    for a in (manual, interp):
        a.sort(order=["t", "track_id"])
        assert np.isfinite(np.column_stack([a[n] for n in ("x", "y", "z", "l", "w", "h", "yaw")])).all()
        assert np.all(a["l"] > 0) & np.all(a["w"] > 0) & np.all(a["h"] > 0)
    dst = out / "dsec" / GROUP / seq
    (dst / "labels").mkdir(parents=True, exist_ok=True)
    np.save(dst / "labels" / "boxes3d.npy", manual)
    np.save(dst / "labels" / "boxes3d_interp.npy", interp)
    for name, obj in (("classes.json", NAMES), ("chunks.json", records), ("track_id_mapping.json", mapping)):
        write_json(dst / "labels" / name, obj)
    write_json(dst / "calib.json", {
        "coordinate_frame": "camRect0", "T_lidar_camRect0": lidar_to_cam0.tolist(),
        "published_T_lidar_image0": published.tolist(), "T_camRect1_camRect0": t10.tolist(),
        "K_camRect0": k0.tolist(), "K_camRect1": k1.tolist(),
        "note": "Full official rectification composition used; source publication omits R_rect1."})
    write_json(dst / "meta.json", {
        "source": "dsec3dod", "sequence": seq, "conditions": [chunks[0]["condition"]], "license": "CC BY-NC 4.0",
        "label_source": "manual_lidar_boxes",
        "track_identity": "original obj_ids preserved within chunk, namespaced across chunks",
        "yaw": "atan2(heading_cam_x, heading_cam_z); zero +z; pitch/roll omitted"})
    return {"sequence": seq, "manual_boxes": len(manual), "interpolated_boxes": len(interp), "tracks": next_id}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="step", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--zips", required=True, type=Path, help="folder with the official DSEC zips")
    e.add_argument("--out", required=True, type=Path)
    lab = sub.add_parser("labels")
    lab.add_argument("--labels", required=True, type=Path, help="DSEC-3DOD chunk folders (<chunk>/<chunk>_*.pkl)")
    lab.add_argument("--calibration", required=True, type=Path, help="folder with the DSEC calibration zips")
    lab.add_argument("--out", required=True, type=Path)
    lab.add_argument("--sequences", nargs="*")
    a = p.parse_args()
    if a.step == "extract":
        extract(a.zips, a.out)
        return
    by_seq: dict[str, list] = {}
    for chunk in chunk_table():
        by_seq.setdefault(chunk["sequence"], []).append(chunk)
    for seq in a.sequences or sorted(by_seq):
        print(json.dumps(convert_labels(seq, by_seq[seq], a.labels, a.calibration, a.out)), flush=True)


if __name__ == "__main__":
    main()

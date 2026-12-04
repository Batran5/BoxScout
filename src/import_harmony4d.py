"""Turn one Harmony4D camera into a BoxScout clip plus ground truth, once.

    python -m src.import_harmony4d data/raw/harmony4d/15_mma4.zip --cam cam16 [--clips data/clips]

Writes, for <stem> = h4d_<take>_<cam> (e.g. h4d_mma4_cam16):
  <stem>.mp4           the camera's frames as video (scaled, default 0.5 -> 1920x1080, 20 fps)
  <stem>.gt.json       true person boxes per frame        (read by src.eval_tracks)
  <stem>.gt_pose.json  true arm joints + torso per frame  (read by src.eval_pose)

Harmony4D (MIT) stores ground truth as pickled numpy object arrays. Pickles can run code, so they
are read with an unpickler that only allows numpy array reconstruction and plain containers.

Joints: Harmony4D's 2D poses are SMPL-style (45 joints, the person's own left/right). Only the arm
joints line up with COCO-17, so only those are kept, at their COCO index (others are null).
Torso = SMPL neck (12) to pelvis (0), used to normalise errors.
"""

import argparse
import io
import json
import pickle
import zipfile
from pathlib import Path

import cv2
import numpy as np

from src.video import video_writer

SMPL_TO_COCO = {16: 5, 17: 6, 18: 7, 19: 8, 20: 9, 21: 10}  # shoulders, elbows, wrists
SMPL_PELVIS, SMPL_NECK = 0, 12

_ALLOWED = {
    ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
    ("numpy", "ndarray"), ("numpy", "dtype"), ("builtins", "dict"), ("builtins", "list"),
    ("collections", "OrderedDict"),
}


class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in _ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refusing to load {module}.{name} from a downloaded file")


def load_npy_object(raw: bytes):
    """A .npy holding a pickled object (dtype=object), loaded without allowing arbitrary code."""
    f = io.BytesIO(raw)
    version = np.lib.format.read_magic(f)
    reader = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
    _, _, dtype = reader(f)
    if dtype != object:
        f.seek(0)
        return np.load(f, allow_pickle=False)
    obj = _SafeUnpickler(f).load()
    return obj.item() if isinstance(obj, np.ndarray) and obj.shape == () else obj


def pose_record(joints: np.ndarray, box, scale: float) -> dict:
    """SMPL-45 joints (full-res px) + box -> {box, kpts (COCO-17, arms only), torso_px}, all scaled."""
    j = np.asarray(joints, float)[:, :2] * scale
    kpts = [None] * 17
    for s, c in SMPL_TO_COCO.items():
        kpts[c] = [round(float(j[s, 0]), 1), round(float(j[s, 1]), 1)]
    return {
        "box": [round(float(v) * scale, 1) for v in box],
        "kpts": kpts,
        "torso_px": round(float(np.linalg.norm(j[SMPL_NECK] - j[SMPL_PELVIS])), 1),
    }


def _take_dir(names: list[str]) -> str:
    """'15_mma4/016_mma4/' - the folder holding exo/ and processed_data/."""
    for n in names:
        parts = n.split("/")
        if len(parts) > 2 and parts[2] == "processed_data":
            return "/".join(parts[:2]) + "/"
    raise ValueError("no processed_data/ folder in this archive: is it a Harmony4D take?")


def import_camera(zip_path: Path, cam: str, clips_dir: Path, scale: float = 0.5, fps: float = 20.0,
                  force: bool = False) -> dict[str, Path]:
    z = zipfile.ZipFile(zip_path)
    names = z.namelist()
    take = _take_dir(names)
    stem = f"h4d_{take.rstrip('/').split('/')[-1].split('_', 1)[-1]}_{cam}"
    images = sorted(n for n in names if n.startswith(f"{take}exo/{cam}/images/") and n.endswith(".jpg"))
    if not images:
        raise ValueError(f"no images for {cam} in {zip_path}")
    clips_dir.mkdir(parents=True, exist_ok=True)
    out = {"video": clips_dir / f"{stem}.mp4", "boxes": clips_dir / f"{stem}.gt.json",
           "poses": clips_dir / f"{stem}.gt_pose.json"}
    src = f"Harmony4D {take.rstrip('/')} {cam} (MIT), frames {Path(images[0]).stem}-{Path(images[-1]).stem}, scaled {scale:g}"

    if force or not out["video"].exists():
        def frame(n):
            img = cv2.imdecode(np.frombuffer(z.read(n), np.uint8), cv2.IMREAD_COLOR)
            return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

        first = frame(images[0])
        with video_writer(out["video"], fps, (first.shape[1], first.shape[0])) as w:
            w.write(first)
            for n in images[1:]:
                w.write(frame(n))

    box_frames, pose_frames = [], []
    for n in images:
        frame_id = Path(n).stem
        bkey = f"{take}processed_data/bbox/{cam}/{frame_id}.npy"
        pkey = f"{take}processed_data/poses2d/{cam}/{frame_id}.npy"
        boxes = load_npy_object(z.read(bkey)) if bkey in names else {}
        poses = load_npy_object(z.read(pkey)) if pkey in names else {}
        box_frames.append({p: [round(float(v) * scale, 1) for v in b] for p, b in sorted(boxes.items())})
        pose_frames.append({p: pose_record(poses[p], boxes[p], scale) for p in sorted(boxes) if p in poses})
    json.dump({"source": src, "fps": fps, "frames": box_frames}, open(out["boxes"], "w"))
    json.dump({"source": src, "fps": fps, "joints": "COCO-17 indices; arm joints only (SMPL 16-21), others null",
               "frames": pose_frames}, open(out["poses"], "w"))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m src.import_harmony4d", description=__doc__.splitlines()[0])
    ap.add_argument("zip", type=Path)
    ap.add_argument("--cam", required=True, help="e.g. cam16")
    ap.add_argument("--clips", type=Path, default=Path("data/clips"))
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--fps", type=float, default=20.0, help="Harmony4D exo cameras: 20 fps")
    ap.add_argument("--force", action="store_true", help="re-encode the video even if it exists")
    args = ap.parse_args(argv)
    try:
        out = import_camera(args.zip, args.cam, args.clips, args.scale, args.fps, args.force)
    except (ValueError, KeyError, pickle.UnpicklingError) as e:
        print(f"error: {e}")
        return 2
    for kind, p in out.items():
        print(f"[import] {kind}: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

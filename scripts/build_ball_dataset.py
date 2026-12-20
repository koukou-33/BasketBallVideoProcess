"""Auto pseudo-label high-confidence basketball detections into a YOLO dataset.

Example:
  C:\\Users\\44898\\.conda\\envs\\basketball\\python.exe scripts\\build_ball_dataset.py ^
      --video data\\test.mp4 --out datasets\\ball_v1 --min-conf 0.45 --every 2 --contact-sheet

Output layout (YOLO):
  <out>/images/{train,val}/*.jpg
  <out>/labels/{train,val}/*.txt   (class 0 = basketball, normalized cx cy w h)
  <out>/data.yaml
  <out>/review/contact_*.jpg       (optional, boxes drawn for human review)
Frames with no confident ball are optionally kept as negatives (empty label files).
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from basketball_maker.ball_detector import BallDetectorConfig, MultiStageBallDetector  # noqa: E402


def _load_model(path: str, device: str):
    from ultralytics import YOLO

    return YOLO(path)


def build_contact_sheet(tiles: list[np.ndarray], cols: int = 6, tile_w: int = 320) -> np.ndarray:
    if not tiles:
        return np.zeros((10, 10, 3), np.uint8)
    resized = []
    for t in tiles:
        s = tile_w / t.shape[1]
        resized.append(cv2.resize(t, (tile_w, int(round(t.shape[0] * s)))))
    th = max(r.shape[0] for r in resized)
    rows = []
    for i in range(0, len(resized), cols):
        row = resized[i : i + cols]
        row = [np.pad(r, ((0, th - r.shape[0]), (0, 0), (0, 0))) for r in row]
        while len(row) < cols:
            row.append(np.zeros((th, tile_w, 3), np.uint8))
        rows.append(np.hstack(row))
    return np.vstack(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True, nargs="+", help="One or more input videos")
    ap.add_argument("--out", required=True, help="Output dataset directory")
    ap.add_argument("--model", default="yolo11s.pt", help="COCO YOLO weights for stage-a")
    ap.add_argument("--ball-model", default=None, help="Optional existing ball weights")
    ap.add_argument("--min-conf", type=float, default=0.45, help="Min fused confidence to label")
    ap.add_argument("--every", type=int, default=2, help="Keep every N-th labeled frame (decorrelate)")
    ap.add_argument("--neg-ratio", type=float, default=0.15, help="Fraction of negatives to keep")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--device", default=None)
    ap.add_argument("--contact-sheet", action="store_true", help="Write review contact sheets")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    try:
        import torch

        cuda = torch.cuda.is_available()
    except Exception:
        cuda = False
    device = args.device or ("cuda:0" if cuda else "cpu")
    half = device.startswith("cuda")

    rng = random.Random(args.seed)
    out = Path(args.out)
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    model = _load_model(args.model, device)
    custom = _load_model(args.ball_model, device) if args.ball_model else None

    n_pos = n_neg = 0
    review: list[np.ndarray] = []
    for vid in args.video:
        vpath = Path(vid)
        cap = cv2.VideoCapture(str(vpath))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        det = MultiStageBallDetector(BallDetectorConfig(), model=model, custom_model=custom,
                                     device=device, half=half, fps=fps)
        idx = 0
        kept_since = args.every
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            ball = det.detect(frame, idx)
            split = "val" if rng.random() < args.val_frac else "train"
            stem = f"{vpath.stem}_{idx:06d}"
            h, w = frame.shape[:2]
            if ball is not None and ball.conf >= args.min_conf:
                kept_since += 1
                if kept_since >= args.every:
                    kept_since = 0
                    cv2.imwrite(str(out / "images" / split / f"{stem}.jpg"), frame)
                    bw, bh = max(ball.w, 6.0) * 1.1, max(ball.h, 6.0) * 1.1
                    (out / "labels" / split / f"{stem}.txt").write_text(
                        f"0 {ball.cx / w:.6f} {ball.cy / h:.6f} {bw / w:.6f} {bh / h:.6f}\n"
                    )
                    n_pos += 1
                    if args.contact_sheet:
                        x1, y1, x2, y2 = (int(round(v)) for v in ball.bbox)
                        pad = 60
                        crop = frame[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad].copy()
                        cv2.rectangle(crop, (min(pad, x1), min(pad, y1)),
                                      (min(pad, x1) + x2 - x1, min(pad, y1) + y2 - y1), (0, 255, 0), 1)
                        cv2.putText(crop, f"{idx} {ball.conf:.2f}", (2, 12), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.4, (0, 255, 255), 1)
                        review.append(crop)
            elif ball is None and rng.random() < args.neg_ratio:
                cv2.imwrite(str(out / "images" / split / f"{stem}.jpg"), frame)
                (out / "labels" / split / f"{stem}.txt").write_text("")
                n_neg += 1
            idx += 1
        cap.release()

    (out / "data.yaml").write_text(
        f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: basketball\n",
        encoding="utf-8",
    )
    if args.contact_sheet and review:
        (out / "review").mkdir(exist_ok=True)
        for i in range(0, len(review), 48):
            cv2.imwrite(str(out / "review" / f"contact_{i // 48:03d}.jpg"), build_contact_sheet(review[i:i + 48]))
    print(f"positives={n_pos} negatives={n_neg} -> {out / 'data.yaml'}")
    print("Review contact sheets before training; delete wrong label files to clean the set.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

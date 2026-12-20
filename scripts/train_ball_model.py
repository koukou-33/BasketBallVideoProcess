"""Fine-tune a 1-class 'basketball' YOLO11 detector (safe defaults for RTX 3060 6GB).

Example:
  C:\\Users\\44898\\.conda\\envs\\basketball\\python.exe scripts\\train_ball_model.py ^
      --data datasets\\ball_v1\\data.yaml --base yolo11n.pt --epochs 60

Then use the weights:
  python -m basketball_maker.cli analyze ... --ball-model runs\\ball\\<name>\\weights\\best.pt
"""

from __future__ import annotations

import argparse


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="data.yaml from build_ball_dataset.py")
    ap.add_argument("--base", default="yolo11n.pt", choices=None, help="yolo11n.pt (fast) or yolo11s.pt")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=1024, help="Large imgsz helps 12-20px balls")
    ap.add_argument("--batch", type=int, default=None, help="Default: 8 for n, 4 for s (6GB VRAM safe)")
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=2, help="Low worker count is safer on Windows")
    ap.add_argument("--project", default="runs/ball")
    ap.add_argument("--name", default="basketball")
    ap.add_argument("--patience", type=int, default=20)
    args = ap.parse_args(argv)

    from ultralytics import YOLO

    batch = args.batch or (4 if "s" in args.base.replace(".pt", "")[-1:] else 8)
    model = YOLO(args.base)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=batch,
        device=args.device,
        workers=args.workers,
        project=args.project,
        name=args.name,
        patience=args.patience,
        single_cls=True,
        amp=True,
        cache=False,
        # Augmentations suited to a small, fast, round object on a fixed camera.
        mosaic=1.0,
        close_mosaic=10,
        scale=0.3,
        degrees=0.0,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5,
        hsv_h=0.01,
        hsv_s=0.5,
        hsv_v=0.4,
        plots=True,
    )
    print("Training finished. Best weights under", f"{args.project}/{args.name}*/weights/best.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

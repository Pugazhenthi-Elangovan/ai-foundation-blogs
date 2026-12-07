"""
YOLO26 object detection experiment on Apple Silicon (Mac M4).

Setup:
    python3 -m venv .venv && source .venv/bin/activate
    pip install -U ultralytics opencv-python

Run:
    python yolo26_mac_m4.py                      # inference + latency + val on sample image
    python yolo26_mac_m4.py --train              # also fine-tune on coco8 (tiny dataset)
    python yolo26_mac_m4.py --webcam             # live webcam (camera 0); q / Esc / Ctrl+C to stop
    python yolo26_mac_m4.py --source 1           # numeric source = live camera 1
    python yolo26_mac_m4.py --source video.mp4 --live   # stream a video file with a window
"""
import argparse
import time

import cv2
import torch
from ultralytics import YOLO

SAMPLE = "https://ultralytics.com/images/bus.jpg"


def pick_device() -> str:
    # MPS = Apple GPU via Metal Performance Shaders
    return "mps" if torch.backends.mps.is_available() else "cpu"


def run_live(model, source, imgsz, conf, device):
    """Stream frames one at a time (stream=True keeps memory flat) and show them.
    Stop with q or Esc in the video window, or Ctrl+C in the terminal."""
    print("Live mode: press 'q' or Esc in the window (or Ctrl+C) to stop.")
    frames, t0 = 0, time.perf_counter()
    try:
        for r in model.predict(source=source, stream=True, imgsz=imgsz,
                               conf=conf, device=device, verbose=False):
            frame = r.plot()  # frame with boxes drawn

            frames += 1
            fps = frames / (time.perf_counter() - t0)
            cv2.putText(frame, f"{fps:.1f} FPS | {len(r.boxes)} objects", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

            cv2.imshow("YOLO26 live", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        print(f"Stopped after {frames} frames "
              f"(avg {frames / max(time.perf_counter() - t0, 1e-9):.1f} FPS).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="yolo26s.pt",
                    help="yolo26n/s/m/l/x.pt (auto-downloaded on first use)")
    ap.add_argument("--source", default=SAMPLE,
                    help="image/video path, URL, or camera index (e.g. 0)")
    ap.add_argument("--webcam", action="store_true", help="shortcut for live camera 0")
    ap.add_argument("--live", action="store_true",
                    help="force live streaming window for the given source")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    device = pick_device()
    print(f"torch {torch.__version__} | device: {device}")

    model = YOLO(args.weights)

    # ---- Live mode (webcam / numeric source / --live) ------------------
    if args.webcam:
        args.source = "0"
    if args.webcam or args.live or str(args.source).isdigit():
        source = int(args.source) if str(args.source).isdigit() else args.source
        run_live(model, source, args.imgsz, args.conf, device)
        return

    # ---- 1. Inference -------------------------------------------------
    results = model.predict(
        source=args.source,
        imgsz=args.imgsz,
        conf=args.conf,
        device=device,
        save=True,          # annotated output goes to runs/detect/predict*
    )
    for r in results[:1]:
        print(f"\nDetections in first frame: {len(r.boxes)}")
        for box in r.boxes:
            cls_id = int(box.cls)
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            print(f"  {r.names[cls_id]:<12} conf={float(box.conf):.2f} "
                  f"box=({x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f})")

    # ---- 2. Simple latency measurement ---------------------------------
    model.predict(SAMPLE, imgsz=args.imgsz, device=device, verbose=False)  # warm-up
    n = 30
    t0 = time.perf_counter()
    for _ in range(n):
        model.predict(SAMPLE, imgsz=args.imgsz, device=device, verbose=False)
    dt = (time.perf_counter() - t0) / n * 1000
    print(f"\nAvg end-to-end latency ({device}): {dt:.1f} ms/img")

    # ---- 3. Validation on COCO8 ----------------------------------------
    metrics = model.val(data="coco8.yaml", imgsz=args.imgsz, device=device)
    print(f"mAP50-95: {metrics.box.map:.3f} | mAP50: {metrics.box.map50:.3f}")

    # ---- 4. Optional fine-tuning ---------------------------------------
    if args.train:
        # workers=0 avoids multiprocessing hangs sometimes seen on macOS
        model.train(
            data="coco8.yaml",   # swap for your own dataset.yaml
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=device,
            workers=0,
        )
        # Weights land in runs/detect/train*/weights/best.pt

    # ---- 5. Export for Apple deployment (CoreML) -----------------------
    # model.export(format="coreml", imgsz=args.imgsz)


if __name__ == "__main__":
    main()

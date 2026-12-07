import torch
import argparse
from ultralytics import YOLO
import time
import cv2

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
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()

    device = pick_device()
    print(f"torch {torch.__version__} | device: {device}")

    model = YOLO("yolo26s.pt")
    run_live(model, 0, args.imgsz, args.conf, device)


if __name__ == "__main__":
    main()

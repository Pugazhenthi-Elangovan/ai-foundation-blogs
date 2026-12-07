# Blog 4 — Evolutions of CNN (Part I)

Code for the post: [Evolutions of CNN - Part I](https://scalability.hashnode.dev/evolutions-of-cnn-part-i)

The post looks at how CNN architectures evolved for image classification — LeNet, AlexNet, VGGNet, GoogLeNet/Inception, ResNet, MobileNet, EfficientNet — and revisits the shared components (convolution, ReLU, pooling, fully-connected layers, dropout). It then introduces object detection and demos **YOLO26** live on Apple Silicon.

## Files

| File | What it shows |
|---|---|
| `live_stream.py` | The live webcam demo from the post: streams frames with `stream=True`, draws boxes + an FPS/object counter overlay, and stops on `q`/`Esc`/`Ctrl+C`. |
| `yolo_26.py` | The fuller local experiment: sample-image inference, latency measurement, COCO8 validation (`mAP50-95`/`mAP50`), optional fine-tuning, and a commented CoreML export. Supports webcam and arbitrary image/video sources. |

Both use Ultralytics **YOLO26** with automatic device selection: Apple GPU (`mps`) when available, otherwise CPU.

## Setup

From the repo root (`ai-foundation-blogs/`):

```bash
pip install -r requirements.txt
```

`requirements.txt` already includes `ultralytics`, `torch`, `torchvision`, and `opencv-contrib-python` (provides `cv2`). The post also lists equivalent venv/`uv` commands.

Model weights (e.g. `yolo26s.pt`, `yolo26n.pt`) are **downloaded automatically** on first run and are git-ignored — they are local-only and never committed.

## Run

Live webcam (the post's script):

```bash
# from ai-foundation-blogs/
python blog-4/live_stream.py
```

Extended experiment (uses the sample image by default):

```bash
python blog-4/yolo_26.py                 # inference + latency + COCO8 validation
python blog-4/yolo_26.py --webcam        # live camera 0
python blog-4/yolo_26.py --train         # also fine-tune on coco8 (10 epochs)
python blog-4/yolo_26.py --source video.mp4 --live
```

Stop a live window with `q` or `Esc`, or `Ctrl+C` in the terminal.

> The live window needs a desktop session with camera access. `yolo_26.py` writes annotated predictions under `runs/` and downloads the tiny `coco8` dataset for validation (both local-only, git-ignored).

## Credits

- [Ultralytics YOLO26 docs](https://docs.ultralytics.com/models/yolo26)
- AlexNet (Krizhevsky, Sutskever, Hinton, 2012), VGGNet (Visual Geometry Group, 2014), ResNet (He et al., 2015) — see the post's references for full links.

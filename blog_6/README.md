# Blog 6 — Faster R-CNN (Construction Site Detection)

Code for the post: _link coming soon_

An end-to-end object detector using torchvision's **Faster R-CNN**. Unlike blog-5
(Selective Search → AlexNet → SVMs), Faster R-CNN learns region proposals with a
Region Proposal Network (RPN) and shares the backbone features with the detector, so
the whole model is trained in one pass.

## Setup

From the repo root:

```bash
pip install -r requirements.txt
```

**Hugging Face login** (required — the dataset downloads on first run):

1. Create a read token: <https://huggingface.co/settings/tokens>.
2. If gated, accept terms on the [dataset page](https://huggingface.co/datasets/LouisChen15/ConstructionSite).
3. Log in:

```bash
hf auth login                  # interactive (stores token locally)
# or: export HF_TOKEN=hf_xxx   # non-interactive / CI
```

> Older `huggingface_hub`: use `huggingface-cli login`. The dataset is cached in
> `~/.cache/huggingface`; no token is hardcoded.

## Dataset & classes

[`LouisChen15/ConstructionSite`](https://huggingface.co/datasets/LouisChen15/ConstructionSite) — shuffled (`seed=42`), then split:

| Split | Images |
|-------|--------|
| Train | 2000 (from the first 2500 of `train`) |
| Val | 500 (rest of those 2500) |
| Test | 500 from `test` |

| ID | Class | ID | Class |
|----|-------|----|-------|
| 0 | Background | 2 | Rebar |
| 1 | Excavator | 3 | Worker (white hard hat) |

## Files

| File | Purpose |
|------|---------|
| `training/customize_model.py` | Dataset, loaders, model, optimizer, training loop (with tqdm) |
| `inference/test_model.py` | Load checkpoint, run inference, Input/Output visualization |

## Artifact (git-ignored)

| File | Produced by | Used by |
|------|-------------|---------|
| `faster_rcnn_construction.pth` | `training/customize_model.py` | `inference/test_model.py` |

Run all commands from the **repo root** (paths are relative to cwd).

## Training

```bash
python blog_6/training/customize_model.py
```

- Builds the train/val/test loaders from the Construction Site dataset.
- Loads a COCO-pretrained `fasterrcnn_resnet50_fpn` (`min_size=512`, `max_size=768`,
  `trainable_backbone_layers=3`).
- Replaces the classification head with a 4-class `FastRCNNPredictor`.
- Trains for **10 epochs** with SGD (`lr=0.0025`, `momentum=0.9`,
  `weight_decay=0.0005`) and `StepLR` (`step_size=5`, `gamma=0.1`).
- Shows a tqdm progress bar per epoch (live batch loss) and prints the averaged loss
  components + learning rate. (The val loader is built but not evaluated here.)
- Saves `faster_rcnn_construction.pth` after every epoch.

## Inference

Full test set:

```bash
python blog_6/inference/test_model.py
```

Single image from the raw training split (same idea as blog-5's `hf_dataset[3]`):

```bash
python blog_6/inference/test_model.py --image-index 3
```

Options:

| Flag | Default | Meaning |
|------|---------|---------|
| `--image-index` | `None` | Run one `train` split image by index instead of the test set |
| `--model-path` | `faster_rcnn_construction.pth` | Checkpoint to load |
| `--score-threshold` | `0.5` | Minimum score for drawn boxes |

What it does:

- Loads the 4-class model and runs it in eval mode.
- Prints each detection's class, confidence, and box.
- Visualizes a single image as **Input | Output** side by side (aspect ratio
  preserved), with per-class colors:

  | Class | Color |
  |-------|-------|
  | Excavator | red |
  | Rebar | lime |
  | Worker | dodgerblue |

## Notes

- **Run from repo root** — the checkpoint path is relative to the current directory.
- The folder is named `blog_6` (underscore) so it is a valid Python package name, but
  the scripts are run directly and add `../training` to `sys.path`.
- The checkpoint is large and git-ignored — regenerate it with the training step.

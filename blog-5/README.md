# Blog 5 — R-CNN on a Construction Site

A small R-CNN pipeline for detecting construction-site objects:

1. **Selective Search** proposes candidate regions.
2. **AlexNet** (fine-tuned) extracts features from each region.
3. **Per-class SVMs** score regions and **bbox regressors** refine the boxes.
4. **Class-wise NMS** keeps the final detections.

![Ground truth, selective search proposals, and merged proposals](images/region_proposals.png)

*Image from `training/create_region_proposal.py`: Ground Truth | Selective Search proposals | Merged proposals.*

## Setup

Install dependencies from the repo root:

```bash
pip install -r requirements.txt
```

### Hugging Face login

The dataset is downloaded with `datasets.load_dataset(...)` on the first run, so you
must be authenticated with Hugging Face before running any script.

1. Create a **read** token at <https://huggingface.co/settings/tokens>.
2. If the dataset is gated, open the
   [dataset page](https://huggingface.co/datasets/LouisChen15/ConstructionSite) and
   accept its terms.

Then log in with one of these:

```bash
# Option A — interactive CLI (stores the token locally)
hf auth login

# Option B — token from an environment variable (no prompts, good for CI)
export HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxx
```

> Older `huggingface_hub` versions use `huggingface-cli login` instead of
> `hf auth login`.

Once logged in, the dataset is cached locally (typically `~/.cache/huggingface`) and
reused on later runs. No token is ever hardcoded in the scripts.

## Dataset

- [`LouisChen15/ConstructionSite`](https://huggingface.co/datasets/LouisChen15/ConstructionSite) (`train` split, shuffled with `seed=42`, first **300** images).

| ID | Class |
|----|-------|
| 0 | Background |
| 1 | Excavator |
| 2 | Rebar |
| 3 | Worker (white hard hat) |

## Files

| File | Purpose |
|------|---------|
| `training/region_proposals.py` | Precompute Selective Search proposals for all training images |
| `training/create_region_proposal.py` | Build region dataset + fine-tune AlexNet; also visualizes proposals |
| `training/train_svm_n_bbox.py` | Extract FC7/Pool5 features, train per-class SVMs and bbox regressors |
| `training/combine_models.py` | Bundle CNN + SVMs + regressors into one checkpoint |
| `inference/inference_full_script.py` | End-to-end detection and Input/Output visualization |

## Artifacts (repo root, git-ignored)

Run all commands from the **repository root** (scripts use relative paths).

| File | Produced by | Used by |
|------|-------------|---------|
| `ss_proposals_300.pt` | `training/region_proposals.py` | training step 2 |
| `rcnn_alexnet_finetuned.pth` | step 2 | step 3, step 4 |
| `rcnn_svm_models.pkl` | step 3 | step 4 |
| `rcnn_bbox_regressors.pkl` | step 3 | step 4 |
| `rcnn_complete_model.pth` | step 4 | inference |

## Training

### 1) Precompute region proposals

```bash
python blog-5/training/region_proposals.py
```

- Samples **300** training images (shuffled, `seed=42`).
- Runs Selective Search (fast mode, up to **700** proposals per image, `min_size=20`).
- Stores normalized `[xmin, ymin, xmax, ymax]` boxes per `image_id`.
- Saves `ss_proposals_300.pt`, which the next steps load.

### 2) Fine-tune AlexNet

```bash
python blog-5/training/create_region_proposal.py
```

- Loads `ss_proposals_300.pt` and the 300-image subset.
- Matches proposals to GT boxes (`IoU >= 0.5`); others become background.
- Samples up to **32 positives / 96 negatives** per image, crops regions to **227×227**.
- Fine-tunes ImageNet AlexNet (final layer → 4 classes) for **5 epochs** (SGD, `lr=0.001`).
- Saves `rcnn_alexnet_finetuned.pth`.

Optional: render the proposal comparison image for one sample:

```bash
python blog-5/training/create_region_proposal.py --suggest 3 --no-shuffle --no-show
```

PNGs go to `blog-5/images/proposals/` (use `--no-save-images` to skip, `--merge-iou` to change merge threshold).

### 3) Train SVMs + bbox regressors

```bash
python blog-5/training/train_svm_n_bbox.py
```

- Loads `rcnn_alexnet_finetuned.pth` and rebuilds the same region dataset.
- Extracts **FC7** features (for SVMs) and **Pool5** features (for bbox regression).
- Trains one linear SVM per object class (**1/2/3**) and saves `rcnn_svm_models.pkl`.
- Trains one Ridge bbox regressor per class (positives with `IoU >= 0.5`) and saves `rcnn_bbox_regressors.pkl`.

### 4) Bundle one checkpoint

```bash
python blog-5/training/combine_models.py
```

Combines the CNN, SVMs, and regressors into `rcnn_complete_model.pth`:

```python
{"model_state_dict": ..., "svm_models": ..., "bbox_regressors": ...}
```

## Inference

```bash
python blog-5/inference/inference_full_script.py
```

What it does:

1. Loads `rcnn_complete_model.pth`.
2. Resizes the image to **512×512** and runs Selective Search (up to **200** proposals).
3. Crops each proposal to **227×227**, extracts **FC7/Pool5** once, scores it with every class SVM (classes 1–3; 0 is background).
4. Drops proposals below `SVM_SCORE_THRESHOLD = 0.0`, applies the class bbox regressor, clips boxes.
5. Runs **class-wise NMS** (`NMS_THRESHOLD = 0.3`).
6. Plots **Input | Output** side by side (aspect ratio preserved).

Class colors: Excavator = red, Rebar = lime, Worker = dodgerblue.

The demo runs on image index `3` from the HF `train` split and prints:

```text
Complete R-CNN model loaded!
Generated proposals: 200
Candidates after SVM: <n>
Final detections: <n>
  Excavator: <n>  Rebar: <n>  Worker: <n>
```

## Notes

- **Run from repo root** — model/proposal paths are relative to the current directory.
- Requires `opencv-contrib-python` for `cv2.ximgproc` (Selective Search); see root `requirements.txt`.
- Checkpoints are large and git-ignored; regenerate with the steps above.

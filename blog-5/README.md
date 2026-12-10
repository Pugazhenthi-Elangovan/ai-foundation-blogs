# Blog 5 — R-CNN (Region Proposals)

Code for the post: [CNN Evolution — Part 2: R-CNN](https://scalability.hashnode.dev/cnet-evolution-part-2-r-cnn)

A small R-CNN pipeline on the Construction Site dataset: Selective Search proposes regions → fine-tuned AlexNet extracts features → per-class SVMs score regions and bbox regressors refine them → class-wise NMS outputs detections.

![Ground truth, selective search proposals, and merged proposals](images/region_proposals.png)

*`training/create_region_proposal.py`: Ground Truth | Selective Search proposals | Merged proposals.*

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

> Older `huggingface_hub`: use `huggingface-cli login`. The dataset is cached in `~/.cache/huggingface`; no token is hardcoded.

## Dataset & classes

[`LouisChen15/ConstructionSite`](https://huggingface.co/datasets/LouisChen15/ConstructionSite) — `train` split, shuffled (`seed=42`), first **300** images.

| ID | Class | ID | Class |
|----|-------|----|-------|
| 0 | Background | 2 | Rebar |
| 1 | Excavator | 3 | Worker (white hard hat) |

## Files

| File | Purpose |
|------|---------|
| `training/region_proposals.py` | Precompute Selective Search proposals |
| `training/create_region_proposal.py` | Build region dataset + fine-tune AlexNet; proposal visualization |
| `training/train_svm_n_bbox.py` | Extract FC7/Pool5, train per-class SVMs + bbox regressors |
| `training/combine_models.py` | Bundle CNN + SVMs + regressors into one checkpoint |
| `inference/inference_full_script.py` | End-to-end detection + Input/Output visualization |

## Artifacts (repo root, git-ignored)

Run all commands from the **repo root** (paths are relative to cwd).

| File | Produced by | Used by |
|------|-------------|---------|
| `ss_proposals_300.pt` | step 1 | step 2 |
| `rcnn_alexnet_finetuned.pth` | step 2 | steps 3–4 |
| `rcnn_svm_models.pkl` | step 3 | step 4 |
| `rcnn_bbox_regressors.pkl` | step 3 | step 4 |
| `rcnn_complete_model.pth` | step 4 | inference |

## Training

### 1) Precompute proposals

```bash
python blog-5/training/region_proposals.py
```

Selective Search (fast, up to **700** proposals/image, `min_size=20`) over 300 images → saves `ss_proposals_300.pt` (normalized `[xmin,ymin,xmax,ymax]` per `image_id`).

### 2) Fine-tune AlexNet

```bash
python blog-5/training/create_region_proposal.py
```

Matches proposals to GT (`IoU >= 0.5`, else background), samples **32 pos / 96 neg** per image, crops to **227×227**, fine-tunes ImageNet AlexNet (final layer → 4 classes) for **5 epochs** (SGD, `lr=0.001`) → saves `rcnn_alexnet_finetuned.pth`.

Optional proposal figure: `python blog-5/training/create_region_proposal.py --suggest 3 --no-shuffle --no-show` (PNGs in `blog-5/images/proposals/`).

### 3) Train SVMs + bbox regressors

```bash
python blog-5/training/train_svm_n_bbox.py
```

Extracts **FC7** (SVM input) and **Pool5** (bbox input) features, trains one linear SVM and one Ridge bbox regressor per object class (1–3, positives `IoU >= 0.5`) → saves `rcnn_svm_models.pkl`, `rcnn_bbox_regressors.pkl`.

### 4) Bundle checkpoint

```bash
python blog-5/training/combine_models.py
```

Combines CNN + SVMs + regressors → `rcnn_complete_model.pth` (`model_state_dict`, `svm_models`, `bbox_regressors`).

## Inference

```bash
python blog-5/inference/inference_full_script.py
```

Loads `rcnn_complete_model.pth`, runs Selective Search on a 512×512 image (up to **200** proposals), crops to 227×227, scores with class SVMs (1–3; 0 = background), applies bbox regression, drops scores below `0.0`, runs class-wise NMS (`0.3`), and plots **Input | Output** (aspect-preserved). Colors: Excavator red, Rebar lime, Worker dodgerblue. Demo uses HF `train` image index `3`.

## Notes

- **Run from repo root** — model/proposal paths are relative to cwd.
- Needs `opencv-contrib-python` for `cv2.ximgproc` (Selective Search); see root `requirements.txt`.
- Checkpoints are large and git-ignored — regenerate with the steps above.

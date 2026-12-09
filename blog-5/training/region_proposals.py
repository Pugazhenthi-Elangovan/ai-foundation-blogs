import cv2
import numpy as np
import torch
from datasets import load_dataset
from tqdm import tqdm

# 1. Load dataset and sample 300 training images
hf_dataset = load_dataset("LouisChen15/ConstructionSite", split="train")
subset = hf_dataset.shuffle(seed=42).select(range(300))

# 2. Selective Search helper function
def generate_selective_search_proposals(pil_image, max_proposals=700, min_size=20):
    # Convert PIL RGB to OpenCV BGR
    img_bgr = cv2.cvtColor(np.array(pil_image.convert("RGB")), cv2.COLOR_RGB2BGR)
    orig_h, orig_w = img_bgr.shape[:2]

    # Resize image for faster Selective Search (preserving aspect ratio)
    scale = 512.0 / max(orig_h, orig_w)
    resized_w, resized_h = int(orig_w * scale), int(orig_h * scale)
    img_small = cv2.resize(img_bgr, (resized_w, resized_h))

    # Initialize and run Selective Search
    ss = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()
    ss.setBaseImage(img_small)
    ss.switchToSelectiveSearchFast()  # Use switchToSelectiveSearchQuality() for higher recall
    rects = ss.process()  # Returns [x, y, w, h]

    proposals = []
    for (x, y, w, h) in rects:
        if w < min_size or h < min_size:
            continue
        # Convert to [xmin, ymin, xmax, ymax] and normalize to [0.0, 1.0]
        xmin = x / resized_w
        ymin = y / resized_h
        xmax = (x + w) / resized_w
        ymax = (y + h) / resized_h
        proposals.append([xmin, ymin, xmax, ymax])

        if len(proposals) >= max_proposals:
            break

    return torch.tensor(proposals, dtype=torch.float32) if proposals else torch.zeros((0, 4))

# 3. Precompute and save proposals for all 300 images
cached_proposals = {}
for idx in tqdm(range(len(subset)), desc="Generating Selective Search Proposals"):
    sample = subset[idx]
    img_id = sample["image_id"]
    cached_proposals[img_id] = generate_selective_search_proposals(sample["image"])

torch.save(cached_proposals, "ss_proposals_300.pt")
print(f"Saved proposals for {len(cached_proposals)} images to ss_proposals_300.pt")

import cv2
import torch
from torch import nn
import numpy as np
import matplotlib.pyplot as plt
from torchvision.models import alexnet

from PIL import Image, ImageDraw
from torchvision import transforms
from torchvision.transforms import functional as TF
from torchvision.ops import nms
from datasets import load_dataset

import os
import sys

# Training modules (train_svm_n_bbox, create_region_proposal) live in ../training.
sys.path.append(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "training")
)

from ..training.train_svm_n_bbox import extract_fc7, extract_pool5


# --------------------------------------------------
# Configuration
# --------------------------------------------------

IMAGE_SIZE = 512
REGION_SIZE = 227

MAX_PROPOSALS = 200
SVM_SCORE_THRESHOLD = 0.0
NMS_THRESHOLD = 0.3

CLASS_NAMES = {
    0: "Background",
    1: "Excavator",
    2: "Rebar",
    3: "Worker",
}

# One color per object class for the visualizations.
CLASS_COLORS = {
    1: "red",
    2: "lime",
    3: "dodgerblue",
}

device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

# Load checkpoint
checkpoint = torch.load(
    "rcnn_complete_model.pth",
    map_location="cpu",
    weights_only=False
)

# Recreate AlexNet architecture
model = alexnet(weights=None)
model.classifier[6] = nn.Linear(4096, 4)

# Load trained CNN weights
model.load_state_dict(checkpoint["model_state_dict"])
model = model.to(device)
model.eval()

# Load SVMs and bbox regressors
svm_models = checkpoint["svm_models"]
bbox_regressors = checkpoint["bbox_regressors"]

# Class 0 is Background and has no SVM/regressor, so only real object
# classes (1, 2, 3) are detected.
OBJECT_CLASS_IDS = sorted(class_id for class_id in svm_models if class_id != 0)

#class_names = checkpoint["class_names"]

# Recreate FC7 feature extractor
feature_extractor = nn.Sequential(
    *list(model.classifier.children())[:-1]
)

feature_extractor.eval()

print("Complete R-CNN model loaded!")


# --------------------------------------------------
# 1. Image preprocessing
# --------------------------------------------------

image_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# --------------------------------------------------
# 2. Generate Selective Search proposals
# --------------------------------------------------

def generate_proposals(image, max_proposals=MAX_PROPOSALS):

    image_np = np.array(image.convert("RGB"))

    h, w = image_np.shape[:2]

    scale = IMAGE_SIZE / max(h, w)

    resized_w = int(w * scale)
    resized_h = int(h * scale)

    resized = cv2.resize(
        image_np,
        (resized_w, resized_h)
    )

    if not hasattr(cv2, "ximgproc"):
        raise RuntimeError(
            "OpenCV ximgproc is missing. Install opencv-contrib-python."
        )

    selective_search = (
        cv2.ximgproc.segmentation
        .createSelectiveSearchSegmentation()
    )

    selective_search.setBaseImage(resized)
    selective_search.switchToSelectiveSearchFast()

    rects = selective_search.process()

    proposals = []

    for x, y, w_box, h_box in rects[:max_proposals]:

        # Convert to normalized coordinates.
        x1 = x / resized_w
        y1 = y / resized_h
        x2 = (x + w_box) / resized_w
        y2 = (y + h_box) / resized_h

        # Convert to 512 x 512 coordinate system.
        proposals.append([
            x1 * IMAGE_SIZE,
            y1 * IMAGE_SIZE,
            x2 * IMAGE_SIZE,
            y2 * IMAGE_SIZE
        ])

    return torch.tensor(proposals, dtype=torch.float32)


# --------------------------------------------------
# 3. Convert proposal to 227 x 227 region
# --------------------------------------------------

def crop_region(image_tensor, box):

    x1, y1, x2, y2 = box.tolist()

    left = max(0, min(int(round(x1)), IMAGE_SIZE - 1))
    top = max(0, min(int(round(y1)), IMAGE_SIZE - 1))
    right = max(left + 1, min(int(round(x2)), IMAGE_SIZE))
    bottom = max(top + 1, min(int(round(y2)), IMAGE_SIZE))

    return TF.resized_crop(
        image_tensor,
        top,
        left,
        bottom - top,
        right - left,
        size=[REGION_SIZE, REGION_SIZE]
    )


# --------------------------------------------------
# 4. Bounding-box correction
# --------------------------------------------------

def apply_bbox_transform(proposal, delta):

    px1, py1, px2, py2 = proposal

    pw = px2 - px1
    ph = py2 - py1

    px = px1 + pw / 2
    py = py1 + ph / 2

    tx, ty, tw, th = delta

    # Prevent exponential overflow.
    tw = np.clip(tw, -5, 5)
    th = np.clip(th, -5, 5)

    pred_cx = tx * pw + px
    pred_cy = ty * ph + py

    pred_w = np.exp(tw) * pw
    pred_h = np.exp(th) * ph

    x1 = pred_cx - pred_w / 2
    y1 = pred_cy - pred_h / 2
    x2 = pred_cx + pred_w / 2
    y2 = pred_cy + pred_h / 2

    return np.array([
        np.clip(x1, 0, IMAGE_SIZE),
        np.clip(y1, 0, IMAGE_SIZE),
        np.clip(x2, 0, IMAGE_SIZE),
        np.clip(y2, 0, IMAGE_SIZE)
    ], dtype=np.float32)


# --------------------------------------------------
# 5. Multi-class object detection
# --------------------------------------------------

def detect_objects(image):

    image = image.convert("RGB")

    # Resize and normalize full image.
    image_tensor = image_transform(image)

    # Generate candidate regions.
    proposals = generate_proposals(image)

    print("Generated proposals:", len(proposals))

    proposals = proposals[:MAX_PROPOSALS]

    candidate_boxes = []
    candidate_scores = []
    candidate_class_ids = []

    for proposal in proposals:

        region = crop_region(image_tensor, proposal)

        # Extract FC7 and Pool5 once and reuse them for every class SVM.
        fc7 = extract_fc7(region, model, feature_extractor)
        pool5 = extract_pool5(region, model)

        fc7_np = fc7.numpy().reshape(1, -1)
        pool5_np = pool5.numpy().reshape(1, -1)

        # Score this proposal against every object class.
        for class_id in OBJECT_CLASS_IDS:

            svm = svm_models[class_id]

            score = svm.decision_function(fc7_np)[0]

            if score < SVM_SCORE_THRESHOLD:
                continue

            # Predict bbox adjustment for this class.
            if class_id in bbox_regressors:
                delta = bbox_regressors[class_id].predict(pool5_np)[0]
                corrected_box = apply_bbox_transform(
                    proposal.numpy(),
                    delta
                )
            else:
                # No regressor was trained for this class; keep the proposal.
                corrected_box = proposal.numpy()

            if corrected_box[2] <= corrected_box[0]:
                continue

            if corrected_box[3] <= corrected_box[1]:
                continue

            candidate_boxes.append(corrected_box)
            candidate_scores.append(score)
            candidate_class_ids.append(int(class_id))

    if len(candidate_boxes) == 0:
        print("No proposals passed the SVM score threshold.")
        return [], []

    candidate_boxes = np.asarray(candidate_boxes)
    candidate_scores = np.asarray(candidate_scores)
    candidate_class_ids = np.asarray(candidate_class_ids)

    print("Candidates after SVM:", len(candidate_boxes))

    # Keep pre-NMS candidates for visualization.
    candidates = [
        {
            "box": box,
            "score": score,
            "class_id": class_id,
            "class_name": CLASS_NAMES[class_id],
        }
        for box, score, class_id in zip(
            candidate_boxes, candidate_scores, candidate_class_ids
        )
    ]

    # Class-wise NMS: one class must not suppress another class.
    detections = []

    for class_id in OBJECT_CLASS_IDS:

        class_mask = candidate_class_ids == class_id

        if not class_mask.any():
            continue

        class_boxes = torch.tensor(
            candidate_boxes[class_mask],
            dtype=torch.float32
        )
        class_scores = torch.tensor(
            candidate_scores[class_mask],
            dtype=torch.float32
        )

        keep = nms(
            class_boxes,
            class_scores,
            NMS_THRESHOLD
        ).numpy()

        class_indices = np.where(class_mask)[0]

        for idx in keep:
            original_idx = class_indices[idx]
            detections.append({
                "box": candidate_boxes[original_idx],
                "score": candidate_scores[original_idx],
                "class_id": int(candidate_class_ids[original_idx]),
                "class_name": CLASS_NAMES[
                    int(candidate_class_ids[original_idx])
                ],
            })

    return candidates, detections


# --------------------------------------------------
# 6. Test one image and visualize
# --------------------------------------------------

def draw_detections(image, detections, color=None, width=3):
    """Draw detection boxes on an aspect-preserving copy of the image.

    Detection boxes live in the 512 x 512 inference space. Here they are scaled
    proportionally to the display size so the image keeps its original aspect
    ratio (no stretching).

    When `color` is None, each box uses its class color and label.
    """
    image_width, image_height = image.size

    # Preserve aspect ratio: longest side becomes IMAGE_SIZE.
    scale = IMAGE_SIZE / max(image_width, image_height)
    display_width = max(1, int(image_width * scale))
    display_height = max(1, int(image_height * scale))

    display_image = image.resize((display_width, display_height)).copy()
    draw = ImageDraw.Draw(display_image)

    for detection in detections:
        x1, y1, x2, y2 = detection["box"]
        score = detection["score"]

        # Map from 512 x 512 inference coordinates to the display size.
        x1 = x1 / IMAGE_SIZE * display_width
        y1 = y1 / IMAGE_SIZE * display_height
        x2 = x2 / IMAGE_SIZE * display_width
        y2 = y2 / IMAGE_SIZE * display_height

        class_id = detection.get("class_id", 1)
        class_name = detection.get("class_name", CLASS_NAMES.get(class_id, str(class_id)))
        box_color = color or CLASS_COLORS.get(class_id, "white")

        draw.rectangle([x1, y1, x2, y2], outline=box_color, width=width)
        draw.text(
            (x1, max(0, y1 - 15)),
            f"{class_name}: {score:.2f}",
            fill=box_color
        )

    return display_image


# Select an image from your Hugging Face dataset.


hf_dataset = load_dataset("LouisChen15/ConstructionSite", split="train")

for image_idx in [3]:
    test_image = hf_dataset[image_idx]["image"].convert("RGB")

    candidates, detections = detect_objects(test_image)

    output_image = draw_detections(test_image, detections, width=3)

    # Use the same aspect-preserving size as the output for the input panel.
    input_image = test_image.resize(output_image.size).copy()

    print("Final detections:", len(detections))
    for class_id in OBJECT_CLASS_IDS:
        count = sum(1 for d in detections if d["class_id"] == class_id)
        print(f"  {CLASS_NAMES[class_id]}: {count}")

    fig, (ax_input, ax_output) = plt.subplots(1, 2, figsize=(16, 8))

    ax_input.imshow(input_image)
    ax_input.set_title("Input")
    ax_input.axis("off")

    ax_output.imshow(output_image)
    ax_output.set_title(f"Output ({len(detections)} detections)")
    ax_output.axis("off")

    fig.suptitle("R-CNN - Predicted Output")
    plt.tight_layout()
    plt.show()

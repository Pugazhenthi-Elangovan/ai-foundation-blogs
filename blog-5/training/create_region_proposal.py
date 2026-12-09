import torch
from torchvision.ops import box_iou
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from datasets import load_dataset
import random
from torchvision.transforms import functional as F
from tqdm.auto import tqdm
import torch.nn as nn
from torchvision.models import alexnet, AlexNet_Weights
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import time
import cv2
import numpy as np
import os


def match_proposals_to_gt(proposals, gt_boxes, gt_labels, iou_threshold=0.5):
    """
    proposals: [N, 4]  - Selective Search boxes
    gt_boxes:  [M, 4]  - Ground-truth boxes
    gt_labels: [M]     - Ground-truth class IDs

    Returns:
        labels:       [N] - Assigned class per proposal (0 = background)
        max_ious:     [N] - Maximum IoU for each proposal
        matched_gt:   [N] - Index of matched GT box (-1 = no match)
    """

    num_proposals = proposals.shape[0]

    # Default every proposal to background
    labels = torch.zeros(num_proposals, dtype=torch.long)
    max_ious = torch.zeros(num_proposals)
    matched_gt = torch.full((num_proposals,), -1, dtype=torch.long)

    # No ground-truth objects in this image
    if gt_boxes.numel() == 0 or num_proposals == 0:
        return labels, max_ious, matched_gt

    # Shape: [num_proposals, num_gt_boxes]
    ious = box_iou(proposals, gt_boxes)

    # Find the best matching GT box for each proposal
    max_ious, matched_gt = ious.max(dim=1)

    # Assign the matched object's class when IoU >= threshold
    positive_mask = max_ious >= iou_threshold
    labels[positive_mask] = gt_labels[matched_gt[positive_mask]]

    return labels, max_ious, matched_gt


def default_image_transform():
    return transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])


def suggest_regions(image, max_proposals=700, min_size=20):
    """Run selective search on a PIL image and return normalized [N, 4] proposals.

    Boxes are returned as [xmin, ymin, xmax, ymax] in normalized [0, 1] coords
    (relative to the original image size), matching the format stored in
    ss_proposals_300.pt.
    """
    img_bgr = cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)
    orig_h, orig_w = img_bgr.shape[:2]

    # Resize image for faster Selective Search (preserving aspect ratio)
    scale = 512.0 / max(orig_h, orig_w)
    resized_w, resized_h = int(orig_w * scale), int(orig_h * scale)
    img_small = cv2.resize(img_bgr, (resized_w, resized_h))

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


def merge_proposals(proposals, iou_threshold=0.5):
    """Merge overlapping proposals into larger regions (union of boxes).

    This gives a coarser set of region suggestions by greedily merging boxes
    whose IoU exceeds the threshold.
    """
    if proposals.numel() == 0:
        return proposals

    merged = proposals.clone().tolist()
    changed = True
    while changed:
        changed = False
        i = 0
        while i < len(merged):
            box_i = torch.tensor(merged[i], dtype=torch.float32).unsqueeze(0)
            rest = torch.tensor(merged[i + 1:], dtype=torch.float32)
            if rest.numel() == 0:
                i += 1
                continue
            ious = box_iou(box_i, rest)[0]
            overlap = torch.where(ious >= iou_threshold)[0]
            if len(overlap) == 0:
                i += 1
                continue
            # Merge box_i with the first overlapping box (union) and restart scan.
            j = i + 1 + overlap[0].item()
            a, b = merged[i], merged[j]
            merged[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
            merged.pop(j)
            changed = True
    return torch.tensor(merged, dtype=torch.float32)


def save_proposals(path, image_idx, image_id, proposals):
    """Save one image's segmentation proposals so they can be merged later.

    Keeping image_id lets a later `--merge-only` run find the same image even
    if the subset is loaded in a different order.
    """
    torch.save(
        {
            "image_idx": image_idx,
            "image_id": image_id,
            "proposals": proposals,
        },
        path,
    )
    print(f"Saved {len(proposals)} proposals to {path}")


def load_proposals(path):
    """Load proposals saved by `save_proposals`. Returns (image_idx, image_id, proposals)."""
    payload = torch.load(path)
    if not isinstance(payload, dict) or "proposals" not in payload:
        raise SystemExit(
            f"{path} is not a saved single-image proposal file "
            "(expected a dict with a 'proposals' key)."
        )
    return payload.get("image_idx"), payload.get("image_id"), payload["proposals"]


def proposals_for_image(image_idx, subset, max_proposals=700, min_size=20, merge_iou=None):
    """Suggest selective-search regions for one image by dataset index.

    Args:
        image_idx: index into `subset`.
        subset: HuggingFace dataset/subset containing the image.
        max_proposals: max proposals to return from selective search.
        min_size: minimum proposal width/height in pixels (in resized space).
        merge_iou: when set, merge overlapping proposals with this IoU threshold.

    Returns:
        (image, proposals) where proposals are normalized [N, 4] xyxy boxes.
    """
    image = subset[image_idx]["image"].convert("RGB")
    proposals = suggest_regions(image, max_proposals=max_proposals, min_size=min_size)
    if merge_iou is not None:
        proposals = merge_proposals(proposals, iou_threshold=merge_iou)
    return image, proposals


class RCNNConstructionDataset(Dataset):
    def __init__(self, hf_subset, proposals_map, transform=None, img_size=512):
        self.data = hf_subset
        self.proposals_map = proposals_map
        self.transform = transform
        self.img_size = img_size
        self.class_map = {
            "excavator": 1,
            "rebar": 2,
            "worker_with_white_hard_hat": 3
        }

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]
        img_id = sample["image_id"]
        image = sample["image"].convert("RGB")

        # 1. Extract and scale ground-truth boxes
        gt_boxes, gt_labels = [], []
        for class_name, class_id in self.class_map.items():
            for box in (sample[class_name] or []):
                gt_boxes.append([coord * self.img_size for coord in box])
                gt_labels.append(class_id)

        gt_boxes_tensor = torch.tensor(gt_boxes, dtype=torch.float32) if gt_boxes else torch.zeros((0, 4))
        gt_labels_tensor = torch.tensor(gt_labels, dtype=torch.int64) if gt_labels else torch.zeros((0,), dtype=torch.int64)

        # 2. Load and scale precomputed Selective Search proposals
        norm_proposals = self.proposals_map.get(img_id, torch.zeros((0, 4)))
        scaled_proposals = norm_proposals * self.img_size

        # 3. Match Selective Search proposals with GT boxes
        proposal_labels, proposal_ious, matched_gt = match_proposals_to_gt(
            scaled_proposals,
            gt_boxes_tensor,
            gt_labels_tensor,
            iou_threshold=0.5
        )

        if self.transform:
            image = self.transform(image)

        target = {
            "boxes": gt_boxes_tensor,
            "labels": gt_labels_tensor,
            "proposals": scaled_proposals,
            "proposal_labels": proposal_labels,
            "proposal_ious": proposal_ious,
            "matched_gt": matched_gt,
            "image_id": img_id
        }
        return image, target


def rcnn_collate_fn(batch):
    images = torch.stack([item[0] for item in batch], dim=0)
    targets = [item[1] for item in batch]
    return images, targets


class RCNNRegionDataset(Dataset):

    def __init__(
        self,
        image_dataset,
        max_positive=32,
        max_negative=96
    ):
        self.image_dataset = image_dataset
        self.samples = []

        # Build a list of (image_index, box, class_label)
        for image_idx in range(len(image_dataset)):

            _, target = image_dataset[image_idx]

            proposals = target["proposals"]
            gt_boxes = target["boxes"]
            gt_labels = target["labels"]

            # Include GT boxes as positive training regions
            regions = torch.cat([proposals, gt_boxes], dim=0)

            # Match all regions against ground-truth boxes
            labels, ious, matched_gt = match_proposals_to_gt(
                regions,
                gt_boxes,
                gt_labels,
                iou_threshold=0.5
            )

            # Positive: IoU >= 0.5
            positive_indices = torch.where(labels > 0)[0]

            # Negative/background: 0.1 <= IoU < 0.5
            negative_indices = torch.where(
                (labels == 0) &
                (ious >= 0.1)
            )[0]

            # Sample regions to control dataset size and class imbalance
            positive_indices = positive_indices.tolist()
            negative_indices = negative_indices.tolist()

            positive_indices = random.sample(
                positive_indices,
                min(len(positive_indices), max_positive)
            )

            negative_indices = random.sample(
                negative_indices,
                min(len(negative_indices), max_negative)
            )

            selected_indices = positive_indices + negative_indices

            for region_idx in selected_indices:
                self.samples.append((
                    image_idx,
                    regions[region_idx].clone(),
                    labels[region_idx].item()
                ))

        print("Total training regions:", len(self.samples))

    def __len__(self):
        return len(self.samples)



    def __getitem__(self, idx):

        image_idx, box, label = self.samples[idx]

        # Retrieve the resized and normalized full image
        image, _ = self.image_dataset[image_idx]

        # Coordinates are in 512 x 512 image space
        x1, y1, x2, y2 = box.tolist()

        # Keep crop coordinates inside image boundaries
        image_h, image_w = image.shape[-2:]

        left = max(0, min(int(x1), image_w - 1))
        top = max(0, min(int(y1), image_h - 1))
        right = max(left + 1, min(int(x2), image_w))
        bottom = max(top + 1, min(int(y2), image_h))

        # Crop proposal and resize to AlexNet input size
        region = F.resized_crop(
            image,
            top=top,
            left=left,
            height=bottom - top,
            width=right - left,
            size=[227, 227]
        )

        return region, torch.tensor(label, dtype=torch.long)


device = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cpu"
)

criterion = nn.CrossEntropyLoss()


def load_training_subset(proposals_path="ss_proposals_300.pt", split="train", sample_size=300, seed=42, shuffle=True):
    proposals_dict = torch.load(proposals_path)
    hf_dataset = load_dataset("LouisChen15/ConstructionSite", split=split)
    if shuffle:
        subset = hf_dataset.shuffle(seed=seed).select(range(sample_size))
    else:
        subset = hf_dataset.select(range(sample_size))
    return proposals_dict, subset


def find_image_index_by_id(subset, image_id):
    """Return the subset index for a given sample image_id, or None if not found."""
    for idx in range(len(subset)):
        if subset[idx]["image_id"] == image_id:
            return idx
    return None


def build_rcnn_dataset(subset, proposals_dict, transform=None):
    if transform is None:
        transform = default_image_transform()
    return RCNNConstructionDataset(subset, proposals_dict, transform=transform)


def summarize_proposal_labels(rcnn_dataset, batch_size=4):
    rcnn_loader = DataLoader(
        rcnn_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=rcnn_collate_fn
    )

    images, targets = next(iter(rcnn_loader))

    for i, target in enumerate(targets):
        labels = target["proposal_labels"]
        ious = target["proposal_ious"]

        print(f"\nImage {i}: {target['image_id']}")
        print("Total proposals:", len(labels))

        for class_id, class_name in {
            0: "Background",
            1: "Excavator",
            2: "Rebar",
            3: "Worker"
        }.items():
            count = (labels == class_id).sum().item()
            print(f"{class_name}: {count}")

        print("Maximum IoU:", ious.max().item() if len(ious) else 0)

    return rcnn_loader


def build_region_loader(rcnn_dataset, max_positive=32, max_negative=96, batch_size=32):
    region_dataset = RCNNRegionDataset(
        rcnn_dataset,
        max_positive=max_positive,
        max_negative=max_negative
    )

    train_loader = DataLoader(
        region_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )

    regions, labels = next(iter(train_loader))

    print(regions.shape)  # [32, 3, 227, 227]
    print(labels.shape)   # [32]
    print(labels)

    return region_dataset, train_loader


def build_model(num_classes=4):
    model = alexnet(weights=AlexNet_Weights.IMAGENET1K_V1)
    model.classifier[6] = nn.Linear(4096, num_classes)
    return model.to(device)


def build_optimizer(model, lr=0.001, momentum=0.9, weight_decay=0.0005):
    return torch.optim.SGD(
        model.parameters(),
        lr=lr,
        momentum=momentum,
        weight_decay=weight_decay
    )


def train_cnn(model, train_loader, optimizer, epochs=5):

    total_start = time.time()

    for epoch in range(epochs):

        model.train()
        total_loss = 0
        epoch_start = time.time()

        progress = tqdm(
            train_loader,
            desc=f"Epoch {epoch+1}/{epochs}",
            unit="batch"
        )

        for batch_idx, (regions, labels) in enumerate(progress):

            regions = regions.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(regions)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            avg_loss = total_loss / (batch_idx + 1)

            progress.set_postfix(
                loss=f"{loss.item():.4f}",
                avg_loss=f"{avg_loss:.4f}"
            )

        epoch_time = time.time() - epoch_start

        print(
            f"Epoch {epoch+1} completed | "
            f"Loss: {total_loss / len(train_loader):.4f} | "
            f"Time: {epoch_time:.1f}s"
        )

    total_time = time.time() - total_start

    print(f"\nTraining completed in {total_time / 60:.2f} minutes")


def save_model(model, path="rcnn_alexnet_finetuned.pth"):
    torch.save(model.state_dict(), path)


def visualize_proposals_for_image(image_idx, subset, max_proposals=700, min_size=20, merge_iou=None, max_boxes=100, save_path=None, save_images_dir=None, show=True):
    """Suggest, merge and visualize selective-search regions for one image.

    Renders three panels side by side on the original picture:
        1. Ground Truth boxes
        2. Selective Search proposals (segmentation)
        3. Merged proposals (union of overlapping proposals)

    Saving options:
        save_path: save the *unmerged* segmentation proposals to this .pt file
            (so merging can be run later with `--merge-only`).
        save_images_dir: capture the three-panel comparison as a PNG in this folder.
        show: whether to open the matplotlib window.
    """
    image, raw_proposals = proposals_for_image(
        image_idx,
        subset,
        max_proposals=max_proposals,
        min_size=min_size,
        merge_iou=None,
    )

    if save_path:
        save_proposals(save_path, image_idx, subset[image_idx]["image_id"], raw_proposals)

    # The comparison always needs a merged panel, so default the threshold to 0.5.
    effective_merge_iou = merge_iou if merge_iou is not None else 0.5
    merged_proposals = merge_proposals(raw_proposals, iou_threshold=effective_merge_iou)

    sample = subset[image_idx]
    gt_boxes, gt_labels = [], []
    class_map = {"excavator": 1, "rebar": 2, "worker_with_white_hard_hat": 3}
    for class_name, class_id in class_map.items():
        for box in (sample.get(class_name) or []):
            gt_boxes.append(box)  # already normalized in the HF dataset
            gt_labels.append(class_id)

    save_png = None
    if save_images_dir:
        os.makedirs(save_images_dir, exist_ok=True)
        save_png = os.path.join(save_images_dir, f"proposals_{image_idx}_comparison.png")

    show_proposals_comparison(
        image,
        raw_proposals,
        merged_proposals,
        gt_boxes=gt_boxes or None,
        gt_labels=gt_labels or None,
        max_boxes=max_boxes,
        merge_iou=effective_merge_iou,
        save_path=save_png,
        show=show,
    )

    return image, merged_proposals


def draw_normalized_boxes(ax, boxes, image_width, image_height, color, linewidth=1, labels=None, max_boxes=100, label_facecolor="green"):
    """Draw normalized [N, 4] xyxy boxes on an axis showing an image of the given size."""
    class_names = {1: "Excavator", 2: "Rebar", 3: "Worker"}

    for i, box in enumerate(boxes[:max_boxes]):
        xmin, ymin, xmax, ymax = [float(v) for v in box]

        rect = patches.Rectangle(
            (xmin * image_width, ymin * image_height),
            (xmax - xmin) * image_width,
            (ymax - ymin) * image_height,
            linewidth=linewidth,
            edgecolor=color,
            facecolor="none",
        )
        ax.add_patch(rect)

        if labels is not None:
            name = class_names.get(int(labels[i]), str(int(labels[i])))
            ax.text(
                xmin * image_width,
                ymin * image_height - 5,
                name,
                color="white",
                fontsize=8,
                bbox=dict(facecolor=label_facecolor, alpha=0.8, edgecolor="none", pad=1),
            )


def show_proposals_comparison(image, proposals, merged_proposals, gt_boxes=None, gt_labels=None, max_boxes=100, merge_iou=None, save_path=None, show=True):
    """Render Ground Truth | Selective Search proposals | Merged proposals side by side."""
    image = image.convert("RGB")
    width, height = image.size

    merged_title = "Merged proposals"
    if merge_iou is not None:
        merged_title = f"Merged proposals (IoU>={merge_iou})"

    panels = [
        ("Ground Truth", gt_boxes, gt_labels, "lime", 2),
        ("Selective Search proposals", proposals, None, "deepskyblue", 1),
        (merged_title, merged_proposals, None, "red", 1.5),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(24, 8))

    for ax, (title, boxes, labels, color, linewidth) in zip(axes, panels):
        ax.imshow(image)

        if boxes is not None:
            count = len(boxes)
            draw_normalized_boxes(
                ax,
                boxes,
                width,
                height,
                color=color,
                linewidth=linewidth,
                labels=labels,
                max_boxes=max_boxes,
            )
            if count > max_boxes:
                title = f"{title} ({max_boxes} of {count})"
            else:
                title = f"{title} ({count})"
        else:
            title = f"{title} (0)"

        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=150)
        print(f"Saved proposal comparison to {save_path}")

    if show:
        plt.show()
    elif save_path:
        plt.close(fig)

    return fig


def show_proposals_original(image, proposals, gt_boxes=None, gt_labels=None, max_boxes=100, title="Selective Search proposals (original image)", save_path=None, show=True):
    """Visualize region proposals on the original (unresized) image.

    Args:
        image: PIL image.
        proposals: [N, 4] boxes in normalized [0, 1] xyxy coords.
        gt_boxes: optional [M, 4] normalized xyxy boxes.
        gt_labels: optional [M] class ids.
        save_path: optional PNG path; the rendered figure is written there.
        show: whether to open the matplotlib window.
    """
    image = image.convert("RGB")
    width, height = image.size

    fig, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(image)

    for box in proposals[:max_boxes]:
        xmin, ymin, xmax, ymax = [float(v) for v in box]
        rect = patches.Rectangle(
            (xmin * width, ymin * height),
            (xmax - xmin) * width,
            (ymax - ymin) * height,
            linewidth=1,
            edgecolor="blue",
            facecolor="none",
            alpha=0.9,
        )
        ax.add_patch(rect)

    class_names = {1: "Excavator", 2: "Rebar", 3: "Worker"}
    if gt_boxes is not None and False:
        for i, box in enumerate(gt_boxes):
            xmin, ymin, xmax, ymax = [float(v) for v in box]
            rect = patches.Rectangle(
                (xmin * width, ymin * height),
                (xmax - xmin) * width,
                (ymax - ymin) * height,
                linewidth=2,
                edgecolor="lime",
                facecolor="none",
            )
            ax.add_patch(rect)
            if gt_labels is not None:
                label = int(gt_labels[i])
                name = class_names.get(label, str(label))
                ax.text(
                    xmin * width,
                    ymin * height - 5,
                    f"GT: {name}",
                    color="white",
                    bbox=dict(facecolor="green", alpha=0.8),
                )

    ax.set_title(f"{title} (showing {min(len(proposals), max_boxes)} of {len(proposals)})")
    ax.axis("off")
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=150)
        print(f"Saved proposal image to {save_path}")

    if show:
        plt.show()
    elif save_path:
        plt.close(fig)


def show_proposals(dataset, idx=0, max_boxes=100):

    image, target = dataset[idx]

    # Undo ImageNet normalization for display
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    image = (image.cpu() * std + mean).clamp(0, 1)
    image = image.permute(1, 2, 0).numpy()

    fig, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(image)

    # Selective Search proposals (blue)
    for box in target["proposals"][:max_boxes]:
        x1, y1, x2, y2 = box.tolist()

        rect = patches.Rectangle(
            (x1, y1), x2-x1, y2-y1,
            linewidth=1,
            edgecolor="blue",
            facecolor="none",
            alpha=0.9
        )
        ax.add_patch(rect)

    # Ground truth (green)
    for box, label in zip(target["boxes"], target["labels"]):
        x1, y1, x2, y2 = box.tolist()

        rect = patches.Rectangle(
            (x1, y1), x2-x1, y2-y1,
            linewidth=2,
            edgecolor="lime",
            facecolor="none"
        )
        ax.add_patch(rect)

        ax.text(x1, y1, f"GT: {label.item()}", color="white",
                bbox=dict(facecolor="green", alpha=0.8))

    ax.set_title("Blue: Selective Search | Green: Ground Truth")
    plt.show()


def show_cropped_regions(region_dataset, start=0, count=12):

    class_names = {
        0: "Background",
        1: "Excavator",
        2: "Rebar",
        3: "Worker"
    }

    fig, axes = plt.subplots(3, 4, figsize=(14, 10))
    axes = axes.flatten()

    for i in range(count):

        region, label = region_dataset[start + i]

        # Undo normalization
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

        region = (region.cpu() * std + mean).clamp(0, 1)
        region = region.permute(1, 2, 0).numpy()

        axes[i].imshow(region)
        axes[i].set_title(class_names[label.item()])
        axes[i].axis("off")

    plt.tight_layout()
    plt.show()


def predict_regions(model, region_dataset, start=0, count=12):

    class_names = {
        0: "Background",
        1: "Excavator",
        2: "Rebar",
        3: "Worker"
    }

    model.eval()

    fig, axes = plt.subplots(3, 4, figsize=(14, 10))
    axes = axes.flatten()

    with torch.no_grad():

        for i in range(count):

            region, true_label = region_dataset[start + i]

            output = model(region.unsqueeze(0).to(device))
            probabilities = torch.softmax(output, dim=1)
            predicted_label = output.argmax(dim=1).item()
            confidence = probabilities[0, predicted_label].item()

            mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

            display_region = (region.cpu() * std + mean).clamp(0, 1)
            display_region = display_region.permute(1, 2, 0).numpy()

            axes[i].imshow(display_region)

            axes[i].set_title(
                f"True: {class_names[true_label.item()]}\n"
                f"Pred: {class_names[predicted_label]} "
                f"({confidence:.2%})"
            )

            axes[i].axis("off")

    plt.tight_layout()
    plt.show()


def main():
    import argparse

    parser = argparse.ArgumentParser(description="RCNN region proposal utilities / training")
    parser.add_argument("--suggest", type=int, metavar="IMAGE_IDX",
                        help="Suggest selective-search regions for one subset index and visualize them on the original image")
    parser.add_argument("--image-id", type=int, default=None,
                        help="Resolve a sample by its image_id (instead of shuffled subset index). Used with --suggest/--no-shuffle.")
    parser.add_argument("--no-shuffle", action="store_true",
                        help="Load the subset without shuffling (so indices match the original dataset order)")
    parser.add_argument("--merge-iou", type=float, default=None,
                        help="Merge overlapping suggested proposals with this IoU threshold (used with --suggest)")
    parser.add_argument("--save-proposals", default=None, metavar="PATH",
                        help="Save the unmerged segmentation proposals from --suggest to PATH (merge them later with --merge-only)")
    parser.add_argument("--save-images", default=None, metavar="DIR",
                        help="Directory for the 3-panel comparison PNG (default: blog-5/images/proposals when --suggest is used)")
    parser.add_argument("--no-save-images", action="store_true",
                        help="Don't write PNGs; only show the matplotlib window")
    parser.add_argument("--no-show", action="store_true",
                        help="Don't open the matplotlib window (useful with --save-images)")
    parser.add_argument("--merge-only", default=None, metavar="PATH",
                        help="Skip segmentation: load proposals from PATH and only merge them (requires --merge-iou)")
    parser.add_argument("--max-proposals", type=int, default=700,
                        help="Max selective-search proposals to generate (used with --suggest)")
    parser.add_argument("--max-boxes", type=int, default=100,
                        help="Max proposal boxes to draw in the visualization")
    parser.add_argument("--train", action="store_true",
                        help="Run the region-dataset training pipeline")
    args = parser.parse_args()

    # Capture PNGs by default (opt out with --no-save-images).
    save_images_dir = args.save_images
    if save_images_dir is None and not args.no_save_images:
        save_images_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "..",
            "images",
            "proposals",
        )

    if args.merge_only is not None:
        if args.merge_iou is None:
            raise SystemExit("--merge-only requires --merge-iou <threshold>")

        image_idx, image_id, proposals = load_proposals(args.merge_only)
        merged = merge_proposals(proposals, iou_threshold=args.merge_iou)
        print(
            f"Loaded {len(proposals)} proposals from {args.merge_only} -> "
            f"{len(merged)} after merging (IoU>={args.merge_iou})"
        )

        if image_id is None:
            return  # Saved file has no image reference, nothing to visualize.

        _, subset = load_training_subset(shuffle=not args.no_shuffle)
        image_idx = find_image_index_by_id(subset, image_id)
        if image_idx is None:
            raise SystemExit(f"image_id {image_id} from {args.merge_only} not found in the loaded subset")

        image = subset[image_idx]["image"].convert("RGB")
        if save_images_dir:
            os.makedirs(save_images_dir, exist_ok=True)
        show_proposals_original(
            image,
            merged,
            max_boxes=args.max_boxes,
            title=f"Merged proposals (IoU>={args.merge_iou})",
            save_path=os.path.join(save_images_dir, f"proposals_{image_idx}_merged.png") if save_images_dir else None,
            show=not args.no_show,
        )
        return

    if args.suggest is not None or args.image_id is not None:
        _, subset = load_training_subset(shuffle=not args.no_shuffle)

        image_idx = args.suggest
        if args.image_id is not None:
            image_idx = find_image_index_by_id(subset, args.image_id)
            if image_idx is None:
                raise SystemExit(f"image_id {args.image_id} not found in the loaded subset (size={len(subset)}, shuffle={not args.no_shuffle})")
            print(f"image_id {args.image_id} -> subset index {image_idx}")

        if image_idx is None:
            raise SystemExit("Provide --suggest <index> or --image-id <id>")

        visualize_proposals_for_image(
            image_idx=image_idx,
            subset=subset,
            max_proposals=args.max_proposals,
            merge_iou=args.merge_iou,
            max_boxes=args.max_boxes,
            save_path=args.save_proposals,
            save_images_dir=save_images_dir,
            show=not args.no_show,
        )
        return

    # Default behavior: run the training pipeline.
    proposals_dict, subset = load_training_subset()
    rcnn_dataset = build_rcnn_dataset(subset, proposals_dict)
    #summarize_proposal_labels(rcnn_dataset)

    region_dataset, train_loader = build_region_loader(rcnn_dataset)

    model = build_model(num_classes=4)
    optimizer = build_optimizer(model)

    train_cnn(model, train_loader, optimizer, epochs=5)
    save_model(model)

    # show_proposals(rcnn_dataset, idx=2)
    # show_cropped_regions(region_dataset, start=6000, count=12)
    # predict_regions(model, region_dataset, start=0, count=12)


if __name__ == "__main__":
    main()

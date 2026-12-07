import torch
from torchvision.ops import box_iou
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from datasets import load_dataset
import random
from torchvision.transforms import functional as F
from tqdm.auto import tqdm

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


# Load precomputed proposals
proposals_dict = torch.load("ss_proposals_300.pt")

hf_dataset = load_dataset("LouisChen15/ConstructionSite", split="train")
subset = hf_dataset.select(range(300))


image_transform = transforms.Compose([
    transforms.Resize((512, 512)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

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

# Initialize Dataset and DataLoader on the 300-image subset
rcnn_dataset = RCNNConstructionDataset(subset, proposals_dict, transform=image_transform)
rcnn_loader = DataLoader(rcnn_dataset, batch_size=4, shuffle=True, collate_fn=rcnn_collate_fn)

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

region_dataset = RCNNRegionDataset(
    rcnn_dataset,
    max_positive=32,
    max_negative=96
)

# CNN training loader
train_loader = DataLoader(
    region_dataset,
    batch_size=32,
    shuffle=True,
    num_workers=0
)

regions, labels = next(iter(train_loader))

print(regions.shape)  # [32, 3, 227, 227]
print(labels.shape)   # [32]
print(labels)

import torch.nn as nn
from torchvision.models import alexnet, AlexNet_Weights

device = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cpu"
)

model = alexnet(weights=AlexNet_Weights.IMAGENET1K_V1)

# 3 object classes + 1 background class
model.classifier[6] = nn.Linear(4096, 4)

model = model.to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.001,
    momentum=0.9,
    weight_decay=0.0005
)

from tqdm.auto import tqdm
import time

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


#train_cnn(model, train_loader, optimizer, epochs=5)


import matplotlib.pyplot as plt
import matplotlib.patches as patches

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


#show_proposals(rcnn_dataset, idx=2)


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


show_cropped_regions(region_dataset, start=6000, count=12)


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


#predict_regions(model, region_dataset, start=0, count=12)

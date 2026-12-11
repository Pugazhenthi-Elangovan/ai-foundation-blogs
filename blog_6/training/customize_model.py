import torch
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import functional as TF
from datasets import load_dataset
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from tqdm.auto import tqdm
import torch.optim as optim

# Class IDs
CLASS_MAP = {
    "excavator": 1,
    "rebar": 2,
    "worker_with_white_hard_hat": 3,
}

CLASS_NAMES = {value: key for key, value in CLASS_MAP.items()}

NUM_CLASSES = 1 + len(CLASS_MAP)  # Background + object classes


class ConstructionDataset(Dataset):

    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):

        row = self.rows[idx]

        image = row["image"].convert("RGB")
        width, height = image.size

        boxes = []
        labels = []

        for class_name, class_id in CLASS_MAP.items():

            for box in row[class_name]:

                x1, y1, x2, y2 = box

                # Normalized coordinates -> pixel coordinates
                x1 *= width
                x2 *= width
                y1 *= height
                y2 *= height

                # Validate bounding box
                x1 = max(0, min(x1, width))
                x2 = max(0, min(x2, width))
                y1 = max(0, min(y1, height))
                y2 = max(0, min(y2, height))

                if x2 <= x1 or y2 <= y1:
                    continue

                boxes.append([x1, y1, x2, y2])
                labels.append(class_id)

        # Faster R-CNN target format
        target = {
            "boxes": torch.as_tensor(
                boxes, dtype=torch.float32
            ).reshape(-1, 4),

            "labels": torch.as_tensor(
                labels, dtype=torch.int64
            ),

            "image_id": torch.tensor([idx]),
        }

        image = TF.to_tensor(image)

        return image, target


def collate_fn(batch):
    return tuple(zip(*batch))


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_splits(train_size=2500, test_size=500, val_size=500, seed=42):
    dataset = load_dataset("LouisChen15/ConstructionSite")

    train_subset = (
        dataset["train"]
        .shuffle(seed=seed)
        .select(range(train_size))
    )

    test_subset = (
        dataset["test"]
        .shuffle(seed=seed)
        .select(range(test_size))
    )

    train_rows = train_subset.select(range(train_size - val_size))
    val_rows = train_subset.select(range(train_size - val_size, train_size))

    return train_rows, val_rows, test_subset


def build_dataloaders(train_rows=None, val_rows=None, test_rows=None, batch_size=2, num_workers=0):
    train_loader = None
    if train_rows is not None:
        train_loader = DataLoader(
            ConstructionDataset(train_rows),
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            collate_fn=collate_fn,
        )

    val_loader = None
    if val_rows is not None:
        val_loader = DataLoader(
            ConstructionDataset(val_rows),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=collate_fn,
        )

    test_loader = None
    if test_rows is not None:
        test_loader = DataLoader(
            ConstructionDataset(test_rows),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=collate_fn,
        )

    return train_loader, val_loader, test_loader


def build_model(num_classes=NUM_CLASSES, trainable_backbone_layers=3):
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
        weights="DEFAULT",
        trainable_backbone_layers=trainable_backbone_layers,
        min_size=512,
        max_size=768,
    )

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    return model


def load_trained_model(model_path, device=None, num_classes=NUM_CLASSES):
    if device is None:
        device = get_device()

    model = build_model(num_classes=num_classes)
    model.load_state_dict(
        torch.load(model_path, map_location=device, weights_only=True)
    )
    model = model.to(device)
    model.eval()
    return model


def build_optimizer(model, lr=0.0025, momentum=0.9, weight_decay=0.0005):
    optimizer = optim.SGD(
        model.parameters(),
        lr=lr,
        momentum=momentum,
        weight_decay=weight_decay,
    )
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)
    return optimizer, scheduler


def train_one_epoch(model, loader, optimizer, device, desc="Training"):

    model.train()

    total_loss = 0.0
    loss_components = {}

    progress = tqdm(loader, desc=desc, leave=False)

    for images, targets in progress:

        images = [image.to(device) for image in images]

        targets = [
            {
                key: value.to(device) if isinstance(value, torch.Tensor) else value
                for key, value in target.items()
            }
            for target in targets
        ]

        optimizer.zero_grad()

        # During training, Faster R-CNN returns loss dictionary
        loss_dict = model(images, targets)

        # Combine all losses
        losses = sum(loss for loss in loss_dict.values())

        losses.backward()
        optimizer.step()

        total_loss += losses.item()

        progress.set_postfix(loss=f"{losses.item():.4f}")

        for name, value in loss_dict.items():
            loss_components[name] = (
                loss_components.get(name, 0.0) + value.item()
            )

    avg_loss = total_loss / len(loader)

    avg_components = {
        name: value / len(loader)
        for name, value in loss_components.items()
    }

    return avg_loss, avg_components


def train(model, train_loader, optimizer, scheduler, device, epochs=10, output_path="faster_rcnn_construction.pth"):
    model = model.to(device)

    for epoch in range(epochs):

        avg_loss, components = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            desc=f"Epoch {epoch+1}/{epochs}",
        )

        scheduler.step()

        print(f"\nEpoch [{epoch+1}/{epochs}]")
        print(f"Total Loss: {avg_loss:.4f}")

        for name, value in components.items():
            print(f"{name}: {value:.4f}")

        print("Learning Rate:", optimizer.param_groups[0]["lr"])

        torch.save(model.state_dict(), output_path)

    return model


def main():
    device = get_device()
    print("Using device:", device)

    train_rows, val_rows, test_rows = load_splits()
    train_loader, val_loader, test_loader = build_dataloaders(
        train_rows, val_rows, test_rows
    )

    model = build_model(num_classes=NUM_CLASSES)
    model = model.to(device)
    print(model)

    optimizer, scheduler = build_optimizer(model)
    train(
        model,
        train_loader,
        optimizer,
        scheduler,
        device,
        epochs=10,
        output_path="faster_rcnn_construction.pth",
    )


if __name__ == "__main__":
    main()

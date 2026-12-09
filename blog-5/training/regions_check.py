import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from datasets import load_dataset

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

        if self.transform:
            image = self.transform(image)

        target = {
            "boxes": gt_boxes_tensor,
            "labels": gt_labels_tensor,
            "proposals": scaled_proposals,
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

# Verify batch output
images, targets = next(iter(rcnn_loader))
print("Batch images:", images.shape)
print("Sample 0 GT boxes:", targets[0]["boxes"].shape)
print("Sample 0 SS proposals:", targets[0]["proposals"].shape)

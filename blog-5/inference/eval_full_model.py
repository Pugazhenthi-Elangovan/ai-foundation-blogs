import torch
import torch.nn as nn

from datasets import load_dataset
from torchvision.models import alexnet
from torchvision import transforms

import os
import sys

# Training modules live in ../training.
sys.path.append(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "training")
)

from ..training.create_region_proposal import RCNNConstructionDataset, RCNNRegionDataset
from ..training.train_svm_n_bbox import extract_fc7, extract_pool5
import joblib  # Not needed for this combined checkpoint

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

#class_names = checkpoint["class_names"]

# Recreate FC7 feature extractor
feature_extractor = nn.Sequential(
    *list(model.classifier.children())[:-1]
)

feature_extractor.eval()

print("Complete R-CNN model loaded!")

print("CNN:", model.training == False)
print("SVM classes:", svm_models.keys())
print("BBox regressors:", bbox_regressors.keys())

for class_id, svm in svm_models.items():
    print(class_id, svm.n_features_in_)

for class_id, regressor in bbox_regressors.items():
    print(class_id, regressor.n_features_in_)

proposals_dict = torch.load("ss_proposals_300.pt")

hf_dataset = load_dataset("LouisChen15/ConstructionSite", split="train")
subset = hf_dataset.shuffle(seed=42).select(range(300))


image_transform = transforms.Compose([
    transforms.Resize((512, 512)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

rcnn_dataset = RCNNConstructionDataset(subset, proposals_dict, transform=image_transform)
region_dataset = RCNNRegionDataset(
    rcnn_dataset,
    max_positive=32,
    max_negative=96
)
region, label = region_dataset[0]

fc7 = extract_fc7(region, model, feature_extractor)
pool5 = extract_pool5(region, model)

print("Region:", region.shape)
print("FC7:", fc7.shape)
print("Pool5:", pool5.shape)

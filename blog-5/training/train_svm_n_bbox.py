from torchvision.models import alexnet
from torch import nn
import torch
import numpy as np
from sklearn.svm import LinearSVC
from create_region_proposal import RCNNRegionDataset, RCNNConstructionDataset, box_iou
from datasets import load_dataset
from torchvision import transforms
from sklearn.svm import SVC
from sklearn.linear_model import Ridge

device = torch.device(
     "mps" if torch.backends.mps.is_available()
     else "cpu"
 )

def load_model_n_feature():
    model = alexnet(weights=None)

    model.classifier[6] = nn.Linear(4096, 4)

    model.load_state_dict(
        torch.load("rcnn_alexnet_finetuned.pth", map_location=device)
    )

    model = model.to(device)

    # Remove the final classification layer
    feature_extractor = nn.Sequential(
        *list(model.classifier.children())[:-1]
    )

    return model, feature_extractor

def extract_fc7(region, model, feature_extractor):
    with torch.no_grad():
        region = region.unsqueeze(0).to(device)

        features = model.features(region)
        features = model.avgpool(features)
        features = torch.flatten(features, 1)

        fc7 = feature_extractor(features)

    return fc7.squeeze(0).cpu()

def extract_pool5(region, model):
    with torch.no_grad():
        region = region.unsqueeze(0).to(device)

        pool5 = model.features(region)
        pool5 = torch.flatten(pool5, 1)

    return pool5.squeeze(0).cpu()

def bbox_transform(proposal, gt_box):
    px1, py1, px2, py2 = proposal
    gx1, gy1, gx2, gy2 = gt_box

    pw = px2 - px1
    ph = py2 - py1
    px = px1 + pw / 2
    py = py1 + ph / 2

    gw = gx2 - gx1
    gh = gy2 - gy1
    gx = gx1 + gw / 2
    gy = gy1 + gh / 2

    tx = (gx - px) / pw
    ty = (gy - py) / ph
    tw = np.log(gw / pw)
    th = np.log(gh / ph)

    return np.array([tx, ty, tw, th], dtype=np.float32)

def extract_features_n_label(model, feature_extractor):
    fc7_features = []
    pool5_features = []
    region_labels = []

    bbox_features = {1: [], 2: [], 3: []}
    bbox_targets = {1: [], 2: [], 3: []}

    # Cache ground-truth annotations to avoid repeatedly loading images.
    gt_cache = {}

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

    for i, (image_idx, proposal, label) in enumerate(region_dataset.samples):

        region, _ = region_dataset[i]

        fc7 = extract_fc7(region, model, feature_extractor)
        pool5 = extract_pool5(region, model)

        fc7_features.append(fc7.numpy())
        pool5_features.append(pool5.numpy())
        region_labels.append(label)

        # Background regions are not used for bbox regression.
        if label == 0:
            continue

        if image_idx not in gt_cache:
            _, target = region_dataset.image_dataset[image_idx]
            gt_cache[image_idx] = target

        target = gt_cache[image_idx]

        gt_boxes = target["boxes"]
        gt_labels = target["labels"]

        proposal_tensor = torch.as_tensor(
            proposal, dtype=torch.float32
        ).reshape(1, 4)

        ious = box_iou(proposal_tensor, gt_boxes)[0]

        # Only match against ground-truth boxes of the same class.
        same_class = gt_labels == label

        if not same_class.any():
            continue

        class_ious = ious.clone()
        class_ious[~same_class] = -1

        best_gt_idx = class_ious.argmax()

        # Use sufficiently overlapping positive regions.
        if class_ious[best_gt_idx] >= 0.5:
            gt_box = gt_boxes[best_gt_idx].numpy()

            bbox_features[label].append(pool5.numpy())
            bbox_targets[label].append(
                bbox_transform(
                    np.asarray(proposal, dtype=np.float32),
                    gt_box
                )
            )

    fc7_features = np.asarray(fc7_features)
    pool5_features = np.asarray(pool5_features)
    region_labels = np.asarray(region_labels)
    return fc7_features, pool5_features, region_labels, bbox_features, bbox_targets


svm_models = {}
import joblib

def train_svm(region_labels, fc7_features):
    for class_id, class_name in {
        1: "excavator",
        2: "rebar",
        3: "worker_with_white_hard_hat"
    }.items():

        # 1 = this object class, 0 = all other regions
        binary_labels = (region_labels == class_id).astype(int)

        svm = SVC(
            kernel="linear",
            C=1.0
        )

        svm.fit(fc7_features, binary_labels)

        svm_models[class_id] = svm

        print(
            f"{class_name}: "
            f"positives={binary_labels.sum()}, "
            f"negatives={(binary_labels == 0).sum()}"
        )

    joblib.dump(svm_models, "rcnn_svm_models.pkl")

bbox_regressors = {}

def train_bbox_regression(bbox_features, bbox_targets):
    for class_id, class_name in {
        1: "excavator",
        2: "rebar",
        3: "worker_with_white_hard_hat"
    }.items():

        X = np.asarray(bbox_features[class_id])
        y = np.asarray(bbox_targets[class_id])

        if len(X) == 0:
            print(f"Skipping {class_name}: no positive training regions")
            continue

        regressor = Ridge(alpha=1000.0)
        regressor.fit(X, y)

        bbox_regressors[class_id] = regressor

        print(f"{class_name}: trained on {len(X)} regions")

    joblib.dump(bbox_regressors, "rcnn_bbox_regressors.pkl")

def main():
    model, feature_extractor = load_model_n_feature()
    model.eval()
    feature_extractor.eval()
    fc7_features, pool5_features, region_labels, bbox_features ,bbox_targets = extract_features_n_label(model, feature_extractor)
    print("FC7:", fc7_features.shape)
    print("Pool5:", pool5_features.shape)
    print("Labels:", region_labels.shape)
    train_svm(region_labels, fc7_features)
    train_bbox_regression(bbox_features, bbox_targets)

if __name__ == "__main__":
    main()

import torch
import joblib

# Load existing trained components
cnn_state = torch.load(
    "rcnn_alexnet_finetuned.pth",
    map_location="cpu",
    weights_only=True
)

svm_models = joblib.load("rcnn_svm_models.pkl")
bbox_regressors = joblib.load("rcnn_bbox_regressors.pkl")

# Combine
checkpoint = {
    "model_state_dict": cnn_state,
    "svm_models": svm_models,
    "bbox_regressors": bbox_regressors
}

# Save as one file
torch.save(checkpoint, "rcnn_complete_model.pth")

print("Combined successfully!")

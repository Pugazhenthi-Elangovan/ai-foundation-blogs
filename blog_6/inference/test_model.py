import argparse
import os
import sys

import matplotlib.pyplot as plt
import torch
from datasets import load_dataset
from PIL import ImageDraw
from torchvision.transforms import functional as TF

# Training modules (customize_model) live in ../training.
sys.path.append(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "training")
)

from customize_model import (
    CLASS_NAMES,
    build_dataloaders,
    get_device,
    load_splits,
    load_trained_model,
)

DISPLAY_SIZE = 768

# One color per object class for the visualization.
CLASS_COLORS = {
    1: "red",
    2: "lime",
    3: "dodgerblue",
}


def draw_detections(image, boxes, labels, scores, score_threshold, width=3):
    """Draw detections on an aspect-preserving copy of the image.

    Faster R-CNN returns boxes in the original image's pixel coordinates, so
    they are scaled proportionally to the display size (no stretching).
    """
    image_width, image_height = image.size

    # Preserve aspect ratio: longest side becomes DISPLAY_SIZE.
    scale = DISPLAY_SIZE / max(image_width, image_height)
    display_width = max(1, int(image_width * scale))
    display_height = max(1, int(image_height * scale))

    display_image = image.resize((display_width, display_height)).copy()
    draw = ImageDraw.Draw(display_image)

    for box, label, score in zip(boxes, labels, scores):
        if score < score_threshold:
            continue

        x1, y1, x2, y2 = box.tolist()

        # Map from original image coordinates to the display size.
        x1 = x1 / image_width * display_width
        y1 = y1 / image_height * display_height
        x2 = x2 / image_width * display_width
        y2 = y2 / image_height * display_height

        class_id = int(label.item())
        class_name = CLASS_NAMES.get(class_id, "unknown")
        box_color = CLASS_COLORS.get(class_id, "white")

        draw.rectangle([x1, y1, x2, y2], outline=box_color, width=width)
        draw.text(
            (x1, max(0, y1 - 15)),
            f"{class_name}: {score.item():.2f}",
            fill=box_color,
        )

    return display_image


def visualize_prediction(image, prediction, score_threshold):
    """Show Input | Output side by side for a single image."""
    boxes = prediction["boxes"].cpu()
    labels = prediction["labels"].cpu()
    scores = prediction["scores"].cpu()

    output_image = draw_detections(
        image, boxes, labels, scores, score_threshold=score_threshold
    )
    input_image = image.resize(output_image.size).copy()

    num_kept = int((scores >= score_threshold).sum().item())

    fig, (ax_input, ax_output) = plt.subplots(1, 2, figsize=(16, 8))

    ax_input.imshow(input_image)
    ax_input.set_title("Input")
    ax_input.axis("off")

    ax_output.imshow(output_image)
    ax_output.set_title(f"Output ({num_kept} detections)")
    ax_output.axis("off")

    fig.suptitle("Faster R-CNN - Predicted Output")
    plt.tight_layout()
    plt.show()


def run_single_image(image_index=3, model_path="faster_rcnn_construction.pth", score_threshold=0.001):
    """Run inference and visualize one image from the raw training split.

    Mirrors blog-5's single-image case (`hf_dataset[image_idx]` with image_idx=3).
    """
    device = get_device()
    print("Using device:", device)

    dataset = load_dataset("LouisChen15/ConstructionSite", split="train")
    image = dataset[image_index]["image"].convert("RGB")

    model = load_trained_model(model_path, device=device)
    model.roi_heads.score_thresh = score_threshold
    model.roi_heads.nms_thresh = 0.2

    image_tensor = TF.to_tensor(image).to(device)

    with torch.no_grad():
        prediction = model([image_tensor])[0]

    boxes = prediction["boxes"].cpu()
    labels = prediction["labels"].cpu()
    scores = prediction["scores"].cpu()

    print(f"\nImage (train[{image_index}])")
    print("Boxes:", boxes.shape)

    for box, label, score in zip(boxes, labels, scores):
        class_name = CLASS_NAMES.get(label.item(), "unknown")
        print(
            class_name,
            "Confidence:", round(score.item(), 4),
            "Box:", box.tolist(),
        )

    visualize_prediction(image, prediction, score_threshold=score_threshold)

    return prediction


def run_inference(model_path="faster_rcnn_construction.pth", score_threshold=0.5):
    device = get_device()
    print("Using device:", device)

    _, _, test_rows = load_splits()
    _, _, test_loader = build_dataloaders(None, None, test_rows)

    model = load_trained_model(model_path, device=device)

    model.roi_heads.score_thresh = 0.5

    total_images = 0
    total_detections = 0

    # Iterate through ALL batches
    with torch.no_grad():
        for images, targets in test_loader:

            images = [image.to(device) for image in images]

            predictions = model(images)

            for image, prediction in zip(images, predictions):

                total_images += 1

                boxes = prediction["boxes"].cpu()
                labels = prediction["labels"].cpu()
                scores = prediction["scores"].cpu()

                print(f"\nImage {total_images}")
                print("Boxes:", boxes.shape)
                print("Labels:", labels.tolist())
                print("Scores:", scores.tolist())

                for box, label, score in zip(
                    boxes, labels, scores
                ):

                    class_name = CLASS_NAMES.get(
                        label.item(), "unknown"
                    )

                    print(
                        class_name,
                        "Confidence:", round(score.item(), 4),
                        "Box:", box.tolist()
                    )

                    total_detections += 1

                # Show the first image as Input | Output, like blog-5.
                if total_images == 1:
                    visualize_prediction(
                        test_rows[total_images - 1]["image"].convert("RGB"),
                        prediction,
                        score_threshold=score_threshold,
                    )

    print("\nInference Summary")
    print("Total images:", total_images)
    print("Total detections:", total_detections)


def main():
    parser = argparse.ArgumentParser(
        description="Faster R-CNN inference on the ConstructionSite dataset"
    )
    parser.add_argument(
        "--image-index",
        type=int,
        default=None,
        help="Run on one image from the raw train split (e.g. 3), like blog-5",
    )
    parser.add_argument(
        "--model-path",
        default="faster_rcnn_construction.pth",
    )
    parser.add_argument(
        "--score-threshold",
        type=float,
        default=0.001,
    )
    args = parser.parse_args()

    if args.image_index is not None:
        run_single_image(
            args.image_index,
            model_path=args.model_path,
            score_threshold=args.score_threshold,
        )
    else:
        run_inference(
            model_path=args.model_path,
            score_threshold=args.score_threshold,
        )


if __name__ == "__main__":
    main()

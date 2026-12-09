import os

from datasets import load_dataset
from huggingface_hub import login
from huggingface_hub import whoami
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches

#login(token=os.environ["HF_TOKEN"])
#print(whoami())

"""
@article{chen2026largepretrainedvisionlanguage,
      title={Are large pre-trained vision language models effective construction safety inspectors},
      author={Chen, Xuezheng and Zou, Zhengbo},
      year={2026},
      volume={7},
      pages={e11},
      journal={Data-Centric Engineering},
      doi={10.1017/dce.2026.10044},
}
"""

dataset = load_dataset(
    "LouisChen15/ConstructionSite"
)

print(dataset["train"][0].keys())

print(dataset["train"][0])

train_df = dataset["train"].remove_columns(["image"]).to_pandas()
test_df = dataset["test"].remove_columns(["image"]).to_pandas()
df = pd.concat([train_df.assign(split="train"), test_df.assign(split="test")], ignore_index=True)

print(f"Total samples: {len(df)} (Train: {len(train_df)}, Test: {len(test_df)})")

# 3. Analyze Safety Rule Violations & Attributes
violation_cols = ["rule_1_violation", "rule_2_violation", "rule_3_violation", "rule_4_violation"]
for col in violation_cols:
    count = df[col].notna().sum()
    print(f"{col}: {count} images ({count / len(df) * 100:.2f}%)")

attributes = ["illumination", "camera_distance", "view", "quality_of_info"]
for attr in attributes:
    print(f"\nDistribution of '{attr}':\n", df[attr].value_counts(dropna=False))

# 4. Visualize a Sample Image with Bounding Boxes
def visualize_sample(split="test", index=0):
    sample = dataset[split][index]
    img = sample["image"]
    print(sample)
    width, height = img.size
    #fig, (ax_original, ax_boxes) = plt.subplots(1, 2, figsize=(18, 8))
    fig, (ax_boxes, ax_boxes2) = plt.subplots(1, 2, figsize=(18, 8))
    #fig, ax_boxes = plt.subplots(1, 1, figsize=(18, 8))

    # Left: the original image, unchanged.
    #ax_original.imshow(img)
    #ax_original.set_title("Label - Excavator")
    #ax_original.axis("off")

    # Right: the same image with bounding boxes drawn.
    ax_boxes.imshow(img)

    def draw_boxes(ax, boxes, color, label):
        if not boxes: return
        for i, box in enumerate(boxes):
            xmin, ymin, xmax, ymax = box
            rect = patches.Rectangle(
                (xmin * width, ymin * height), (xmax - xmin) * width, (ymax - ymin) * height,
                linewidth=2, edgecolor=color, facecolor="none"
            )
            ax.add_patch(rect)
            ax.text(xmin * width, ymin * height - 5, label, color="white", fontsize=9, fontweight="bold",
                    bbox=dict(facecolor=color, alpha=0.7, edgecolor="none", pad=1))

    draw_boxes(ax_boxes, sample["excavator"], "blue", "Excavator")
    draw_boxes(ax_boxes, sample["rebar"], "orange", "Rebar")
    #draw_boxes(ax_boxes, sample["worker_with_white_hard_hat"], "green", "White Hard Hat")
    ax_boxes.set_title("Multiple Instance")
    ax_boxes.axis("off")

    ax_boxes2.imshow(img)
    draw_boxes(ax_boxes2, sample["excavator"], "blue", "Excavator")
    draw_boxes(ax_boxes2, sample["rebar"], "orange", "Rebar")
    draw_boxes(ax_boxes2, sample["worker_with_white_hard_hat"], "green", "White Hard Hat")
    ax_boxes2.set_title("Multiple Instance of all Objects")
    ax_boxes2.axis("off")

    plt.tight_layout()
    plt.show()

visualize_sample("train", 3)

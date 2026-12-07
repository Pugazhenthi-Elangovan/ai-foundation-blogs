import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import nn


# ----------------------------
# 1. Load MNIST data
# ----------------------------
path = Path("MNIST_dataset.pkl")

with path.open("rb") as f:
    data = pickle.load(f, encoding="latin1")

print("Dataset type:", type(data))
(X_train, y_train), (X_val, y_val), (X_test, y_test) = data

X_train_t = torch.tensor(X_train, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.long)
X_val_t = torch.tensor(X_val, dtype=torch.float32)
y_val_t = torch.tensor(y_val, dtype=torch.long)

print("Training examples:", len(X_train_t))
print("Validation examples:", len(X_val_t))


# ----------------------------
# 2. Model definitions
# ----------------------------
class MNISTModel(nn.Module):
    """One hidden layer: 784 -> 256 -> 10."""

    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(32, 16)
        self.relu = nn.ReLU()
        self.output = nn.Linear(16, 10)

    def forward(self, x):
        x = self.hidden(x)
        x = self.relu(x)
        x = self.output(x)
        return x


class MNISTModel_with_2_layers(nn.Module):
    """Two hidden layers: 784 -> 32 -> 16 -> 10."""

    def __init__(self):
        super().__init__()
        self.hidden1 = nn.Linear(784, 32)
        self.hidden2 = nn.Linear(32, 16)
        self.output = nn.Linear(16, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.hidden1(x))
        x = self.relu(self.hidden2(x))
        x = self.output(x)
        return x


class MNISTModel_with_3_layers(nn.Module):
    """Three hidden layers: 784 -> 256 -> 256 -> 128 -> 10."""

    def __init__(self):
        super().__init__()
        self.hidden1 = nn.Linear(784, 256)
        self.hidden2 = nn.Linear(256, 256)
        self.hidden3 = nn.Linear(256, 128)
        self.output = nn.Linear(128, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.hidden1(x))
        x = self.relu(self.hidden2(x))
        x = self.relu(self.hidden3(x))
        x = self.output(x)
        return x


# Choose which architecture to train:
# model = MNISTModel_with_3_layers()
# model = MNISTModel()
model = MNISTModel_with_2_layers()


# ----------------------------
# 3. Loss, optimizer, settings
# ----------------------------
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

batch_size = 128
epochs = 15

# Visualize only the first batch of the first epoch.
VISUALIZE_FIRST_BATCH = True


# ----------------------------
# 4. Visualization helpers
# ----------------------------
def visualize_batch_step(model, images, labels, loss_fn, optimizer):
    """
    Show a single batch's forward pass, gradients, and parameter update.
    The model's parameters are not changed until optimizer.step().
    This function performs exactly one optimizer update on this batch.
    """
    model.train()
    optimizer.zero_grad()

    # Save the parameters before the forward pass / update.
    parameters_before = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
    }

    # Register hooks to capture outputs of linear layers and ReLU.
    activations = {}
    hooks = []

    def make_hook(layer_name):
        def hook(_module, _inputs, output):
            activations[layer_name] = output.detach().cpu()
        return hook

    for name, layer in model.named_modules():
        if isinstance(layer, (nn.Linear, nn.ReLU)):
            hooks.append(
                layer.register_forward_hook(make_hook(name or layer.__class__.__name__))
            )

    # Forward pass: compute predictions and capture layer outputs.
    logits = model(images)
    for hook in hooks:
        hook.remove()

    loss = loss_fn(logits, labels)
    predictions = logits.argmax(dim=1)

    # Plot image, captured layer activations, and the output logits.
    first_image = images[0].detach().cpu().reshape(28, 28)
    first_logits = logits[0].detach().cpu()
    first_prediction = predictions[0].item()
    first_label = labels[0].item()

    layer_items = list(activations.items())
    panel_count = 2 + len(layer_items)
    fig, axes = plt.subplots(
        1, panel_count, figsize=(min(4 * panel_count, 24), 4),
        squeeze=False
    )
    axes = axes[0]

    axes[0].imshow(first_image, cmap="gray")
    axes[0].set_title(f"Input\nTrue label: {first_label}")
    axes[0].axis("off")

    for panel_index, (name, values) in enumerate(layer_items, start=1):
        first_values = values[0].reshape(1, -1).numpy()
        axes[panel_index].imshow(
            first_values, aspect="auto", cmap="coolwarm", interpolation="nearest"
        )
        axes[panel_index].set_title(
            f"{name}\nshape: {tuple(values.shape)}"
        )
        axes[panel_index].set_yticks([])

    output_axis = axes[-1]
    output_axis.bar(range(10), first_logits.numpy())
    output_axis.set_title(
        f"Output logits\nPredicted: {first_prediction}"
    )
    output_axis.set_xlabel("Digit class")
    output_axis.set_xticks(range(10))
    output_axis.set_ylabel("Score")

    fig.suptitle(
        f"Forward pass — batch loss: {loss.item():.4f}",
        fontsize=14
    )
    fig.tight_layout()
    plt.show()

    print("\n--- Forward pass ---")
    print("Batch input shape:", tuple(images.shape))
    print("Logits shape:", tuple(logits.shape))
    print("First image: true label =", first_label,
          "| predicted label =", first_prediction)
    print("First image logits:", first_logits.tolist())
    print("Batch loss:", loss.item())
    print("Parameters changed during forward pass? No (for this MLP).")

    # Backward pass: calculate gradients; parameters still have not changed.
    loss.backward()

    grad_norms = {}
    for name, parameter in model.named_parameters():
        if parameter.grad is not None:
            grad_norms[name] = parameter.grad.detach().norm().item()

    print("\n--- Backward pass ---")
    print("Gradient norms (parameters are still unchanged):")
    for name, norm in grad_norms.items():
        print(f"  {name}: {norm:.6f}")

    # Optimizer update: this is where parameters change.
    optimizer.step()

    update_norms = {}
    for name, parameter in model.named_parameters():
        update_norms[name] = (
            parameter.detach() - parameters_before[name]
        ).norm().item()

    print("\n--- Optimizer update ---")
    print("Parameter-change norms:")
    for name, norm in update_norms.items():
        print(f"  {name}: {norm:.6f}")

    # Plot gradient norms and actual parameter changes.
    names = list(grad_norms.keys())
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))

    axes[0].bar(range(len(names)), [grad_norms[name] for name in names])
    axes[0].set_title("Gradient norm before optimizer update")
    axes[0].set_ylabel("Gradient norm")

    axes[1].bar(range(len(names)), [update_norms[name] for name in names])
    axes[1].set_title("Parameter-change norm after optimizer update")
    axes[1].set_ylabel("Change in parameter tensor")

    for axis in axes:
        axis.set_xticks(range(len(names)))
        axis.set_xticklabels(names, rotation=60, ha="right")

    fig.tight_layout()
    plt.show()


# ----------------------------
# 5. Training and validation
# ----------------------------
for epoch in range(epochs):
    model.train()
    indices = torch.randperm(len(X_train_t))
    total_loss = 0.0

    for start in range(0, len(indices), batch_size):
        batch_indices = indices[start:start + batch_size]
        images = X_train_t[batch_indices]
        labels = y_train_t[batch_indices]

        # The visualization function performs forward, backward, and update
        # for the first batch only. All other batches use the regular loop.
        if VISUALIZE_FIRST_BATCH and epoch == 0 and start == 0:
            visualize_batch_step(model, images, labels, loss_fn, optimizer)
            # Its loss is from before the update, just like a regular batch.
            with torch.no_grad():
                batch_logits_after_update = model(images)
                batch_loss_after_update = loss_fn(
                    batch_logits_after_update, labels
                )
            print(
                "\nLoss on this same batch after its update:",
                f"{batch_loss_after_update.item():.4f}"
            )
        else:
            optimizer.zero_grad()
            logits = model(images)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()

        # Compute a comparable batch loss after the update for epoch reporting.
        # This is only for reporting; it does not change model parameters.
        with torch.no_grad():
            updated_logits = model(images)
            updated_loss = loss_fn(updated_logits, labels)

        total_loss += updated_loss.item() * len(batch_indices)

    # Evaluate after the epoch. No gradients or parameter updates here.
    model.eval()
    with torch.no_grad():
        train_logits = model(X_train_t)
        val_logits = model(X_val_t)

        train_predictions = train_logits.argmax(dim=1)
        val_predictions = val_logits.argmax(dim=1)

        train_acc = (train_predictions == y_train_t).float().mean().item()
        val_accuracy = (val_predictions == y_val_t).float().mean().item()
        val_loss = loss_fn(val_logits, y_val_t).item()

    avg_train_loss = total_loss / len(X_train_t)

    print(
        f"Epoch {epoch + 1:2d} | "
        f"Train loss: {avg_train_loss:.4f} | "
        f"Val loss: {val_loss:.4f} | "
        f"Train accuracy: {train_acc:.2%} | "
        f"Val accuracy: {val_accuracy:.2%}"
    )


# Test data is intentionally not used during training or model selection.

import pickle
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import torch
from torch import nn

# ----------------------------
# 1. Load MNIST data
# ----------------------------
path = Path("MNIST_dataset.pkl")
with path.open("rb") as f:
    data = pickle.load(f, encoding="latin1")

(X_train, y_train), (X_val, y_val), (X_test, y_test) = data
X_train_t = torch.tensor(X_train, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.long)
X_val_t = torch.tensor(X_val, dtype=torch.float32)
y_val_t = torch.tensor(y_val, dtype=torch.long)

print("Training examples:", len(X_train_t))
print("Validation examples:", len(X_val_t))


# ----------------------------
# 2. Model: 784 -> 32 -> 16 -> 10
# ----------------------------
class MNISTModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden1 = nn.Linear(784, 256)
        self.hidden2 = nn.Linear(256, 16)
        self.output = nn.Linear(16, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        h1 = self.relu(self.hidden1(x))
        h2 = self.relu(self.hidden2(h1))
        logits = self.output(h2)
        return logits


model = MNISTModel()
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

batch_size = 128
epochs = 15
VISUALIZE_FIRST_BATCH = True


def draw_neuron_network(image, activations, logits, true_label, predicted_label, loss):
    """Draw numeric activation values inside neuron circles and connect layers.

    For readability, the diagram shows 16 selected input pixels rather than all
    784 input pixels. The actual model still uses all 784 pixels. Connections
    between the two hidden layers and output layer are the model's full layers.
    """
    input_values = image.detach().cpu().reshape(-1)
    # Choose 16 evenly spaced pixels from the 784 input features for display.
    input_indices = torch.linspace(0, 783, steps=16).long()
    shown_inputs = input_values[input_indices]

    h1 = activations["hidden1_relu"].detach().cpu().flatten()
    h1_indices = torch.linspace(0, 255, steps=16).long()
    shown_h1 = h1[h1_indices]
    h2 = activations["hidden2_relu"].detach().cpu().flatten()
    out = logits.detach().cpu().flatten()

    #layers = [shown_inputs, shown_h1, h2, out]
    #labels = ["Input pixels\n(16 of 784 shown)", "Hidden 1 · ReLU\n(16 of 256 shown)", "Hidden 2 · ReLU", "Output logits"]
    layers = [shown_inputs, shown_h1, out]
    labels = ["Input pixels\n(16 of 784 shown)", "Hidden 1 \n(16 of 256 shown)", "Output logits"]
    sizes = [len(v) for v in layers]
    xs = [0.06, 0.34, 0.62, 0.90]

    fig, ax = plt.subplots(figsize=(19, 12))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Use evenly spaced neuron positions, leaving room for layer titles.
    positions = []
    top, bottom = 0.88, 0.10
    for x, values, layer_label in zip(xs, layers, labels):
        count = len(values)
        ys = [0.5] if count == 1 else [top - i * (top - bottom) / (count - 1) for i in range(count)]
        positions.append([(x, y) for y in ys])
        ax.text(x, 0.965, layer_label, ha="center", va="center", fontsize=12, fontweight="bold")

    # Show schematic input-to-hidden connections. Actual first-layer input is 784-D;
    # these lines illustrate a subset of its inputs for legibility.
    # Connect every displayed neuron between subsequent displayed layers.
    for layer_index in range(len(positions) - 1):
        left_positions = positions[layer_index]
        right_positions = positions[layer_index + 1]
        if layer_index == 0:
            # Selected input pixels' actual weights into hidden1.
            weights = model.hidden1.weight.detach().cpu()[:, input_indices]
        elif layer_index == 1:
            weights = model.hidden2.weight.detach().cpu()
        else:
            weights = model.output.weight.detach().cpu()

        max_abs = max(float(weights.abs().max()), 1e-8)
        for right_i, (x2, y2) in enumerate(right_positions):
            for left_i, (x1, y1) in enumerate(left_positions):
                w = float(weights[right_i, left_i])
                # Line width/color encodes the signed weight; all connections remain visible.
                strength = min(abs(w) / max_abs, 1.0)
                color = "#2878B5" if w >= 0 else "#D9534F"
                ax.plot([x1 + 0.012, x2 - 0.012], [y1, y2], color=color,
                        alpha=0.12 + 0.55 * strength, linewidth=0.25 + 1.2 * strength,
                        zorder=1)

    # Draw each neuron with its actual numeric activation/logit inside.
    for layer_index, (values, layer_positions) in enumerate(zip(layers, positions)):
        for neuron_index, ((x, y), value) in enumerate(zip(layer_positions, values)):
            radius = 0.014 if len(values) > 20 else 0.019
            if layer_index == 2:
                # Highlight the currently predicted output neuron.
                face = "#A8DADC" if neuron_index == predicted_label else "#F1FAEE"
            else:
                face = "#E8F1FA"
            circle = Circle((x, y), radius=radius, facecolor=face,
                            edgecolor="#333333", linewidth=0.7, zorder=3)
            ax.add_patch(circle)
            fontsize = 5.5 if len(values) > 20 else 7
            ax.text(x, y, f"{float(value):.2f}", ha="center", va="center",
                    fontsize=fontsize, zorder=4)

    ax.text(0.5, 0.025,
            f"True digit: {true_label}    Predicted digit: {predicted_label}    "
            f"\n"
            "Blue edges = positive weights · Red edges = negative weights · "
            "Edge thickness/opacity indicates relative weight magnitude",
            ha="center", va="center", fontsize=10)
    ax.set_title("One image flowing through the neural network — numeric values inside neurons",
                 fontsize=15, pad=18)
    fig.tight_layout()
    #plt.show(block=False)
    plt.show()
    plt.pause(0.2)


def visualize_first_training_step(images, labels):
    model.train()
    optimizer.zero_grad()

    parameters_before = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
    }

    # Capture actual post-ReLU hidden activations using a small forward hook.
    captured = {}
    def hook_h1(_module, _inputs, output):
        captured["hidden1_relu"] = output.detach()
    def hook_h2(_module, _inputs, output):
        captured["hidden2_relu"] = output.detach()

    hook1 = model.relu.register_forward_hook(hook_h1)
    # The same ReLU module is called twice; use a forward hook that records both calls.
    relu_calls = []
    def capture_relu(_module, _inputs, output):
        relu_calls.append(output.detach())
    hook1.remove()
    hook_relu = model.relu.register_forward_hook(capture_relu)

    logits = model(images)
    hook_relu.remove()
    captured["hidden1_relu"] = relu_calls[0]
    captured["hidden2_relu"] = relu_calls[1]

    loss = loss_fn(logits, labels)
    predictions = logits.argmax(dim=1)
    print("\n")
    print("Act | Prdct | outputs")
    for i in range(int(batch_size)):
        if i == 1:
            draw_neuron_network(
                images[i],
                {key: value[i] for key, value in captured.items()},
                logits[i],
                int(labels[i].item()),
                int(predictions[i].item()),
                float(loss.item()),
            )
        print("", int(labels[i].item())," | ",int(predictions[i].item())," | ",[round(v, 5) for v in logits[i].detach().tolist()])

    print("\n--- Forward pass ---")
    print("Batch input shape:", tuple(images.shape))
    print("Logits shape:", tuple(logits.shape))
    print("First image true label:", int(labels[0].item()))
    print("First image predicted label:", int(predictions[0].item()))
    #print("All 10 output logits:", [round(v, 5) for v in logits[0].detach().tolist()])
    print("Batch loss before update:", round(loss.item(), 6))
    print("Parameters have not been updated during forward pass.")

    # Backprop computes gradients, but still does not change parameters.
    loss.backward()
    print("\n--- Backward pass: actual gradient values ---")
    for name, parameter in model.named_parameters():
        if parameter.grad is not None:
            grad = parameter.grad.detach().flatten().tolist()
            preview = [round(v, 6) for v in grad[:12]]
            print(f"{name}: first {len(preview)} of {len(grad)} gradients = {preview}")

    # Optimizer step changes the parameters.
    optimizer.step()
    print("\n--- Optimizer update: actual parameter changes ---")
    for name, parameter in model.named_parameters():
        delta = (parameter.detach() - parameters_before[name]).flatten().tolist()
        preview = [round(v, 7) for v in delta[:12]]
        print(f"{name}: first {len(preview)} of {len(delta)} changes = {preview}")


# ----------------------------
# 3. Train and evaluate
# ----------------------------
for epoch in range(epochs):
    model.train()
    indices = torch.randperm(len(X_train_t))
    total_loss = 0.0

    for start in range(0, len(indices), batch_size):
        batch_indices = indices[start:start + batch_size]
        images = X_train_t[batch_indices]
        labels = y_train_t[batch_indices]

        if VISUALIZE_FIRST_BATCH and start == batch_size and epoch == 1:
            visualize_first_training_step(images, labels)
        else:
            optimizer.zero_grad()
            logits = model(images)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()

        # Reporting loss on this batch after its optimizer update.
        with torch.no_grad():
            updated_logits = model(images)
            updated_loss = loss_fn(updated_logits, labels)
        total_loss += updated_loss.item() * len(batch_indices)

    model.eval()
    with torch.no_grad():
        train_logits = model(X_train_t)
        val_logits = model(X_val_t)
        train_acc = (train_logits.argmax(dim=1) == y_train_t).float().mean().item()
        val_acc = (val_logits.argmax(dim=1) == y_val_t).float().mean().item()
        val_loss = loss_fn(val_logits, y_val_t).item()

    avg_train_loss = total_loss / len(X_train_t)
    print(
        f"Epoch {epoch + 1:2d} | Train loss: {avg_train_loss:.4f} | "
        f"Val loss: {val_loss:.4f} | Train accuracy: {train_acc:.2%} | "
        f"Val accuracy: {val_acc:.2%}"
    )

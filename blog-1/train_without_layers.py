import pickle
from pathlib import Path

import torch
from torch import nn

"""
MNIST Dataset Citation

If you use this dataset or code in academic work, please cite:

@article{lecun2010mnist,
  title={MNIST handwritten digit database},
  author={LeCun, Yann and Cortes, Corinna and Burges, CJ},
  journal={AT&T Labs [Online]. Available: http://yann.lecun.com/exdb/mnist},
  volume={2},
  year={2010}
}
"""

path = Path("data/MNIST_dataset.pkl")

with path.open("rb") as f:
    data = pickle.load(f, encoding="latin1")

print("Type:", type(data))
(X_train, y_train), (X_val, y_val), (X_test, y_test) = data

# 1. Convert NumPy arrays to PyTorch tensors
X_train_t = torch.tensor(X_train, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.long)

X_val_t = torch.tensor(X_val, dtype=torch.float32)
y_val_t = torch.tensor(y_val, dtype=torch.long)

X_test_t = torch.tensor(X_test, dtype=torch.float32)
y_test_t = torch.tensor(y_test, dtype=torch.long)

# 2. Define a linear classifier
class MNISTModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(784, 10)

    def forward(self, x):
        # Forward pass: Calculate 10 scores for every image
        return self.linear(x)


class MNISTNonLinearModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(784, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        # Forward pass: Calculate 10 scores for every image
        x = self.linear(x)
        x = self.relu(x)    # Non-linear transformation
        return x

class MNISTOneLayerModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.hidden = nn.Linear(784, 256)
        self.output = nn.Linear(256, 10)

    def forward(self, x):
        x = self.hidden(x)   # 784 -> 256
        x = self.output(x)   # 256 -> 10
        return x


model = MNISTOneLayerModel()

# Loss: Compare the scores with the correct labels. Cross-entropy penalizes incorrect predictions.
loss_fn = nn.CrossEntropyLoss()

# Optimizer: Update the weights to reduce the loss.
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

# 4. Train
batch_size = 128
epochs = 30

for epoch in range(epochs):
    model.train()

    # Shuffle the training examples each epoch
    indices = torch.randperm(len(X_train_t))
    total_loss = 0.0

    for start in range(0, len(indices), batch_size):
        batch_indices = indices[start:start + batch_size]

        images = X_train_t[batch_indices]
        labels = y_train_t[batch_indices]

        # Forward pass: make predictions
        logits = model(images)

        # Measure prediction error
        loss = loss_fn(logits, labels)

        # Backpropagation and weight update
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(batch_indices)

    # Evaluate on validation data
    model.eval()
    with torch.no_grad():
        train_logits = model(X_train_t)
        val_logits = model(X_val_t)
        val_loss = loss_fn(val_logits, y_val_t).item()
        val_predictions = val_logits.argmax(dim=1)
        train_acc = (
                train_logits.argmax(dim=1) == y_train_t
            ).float().mean().item()
        val_accuracy = (
            val_predictions == y_val_t
        ).float().mean().item()

    avg_train_loss = total_loss / len(X_train_t)

    print(
        f"Epoch {epoch + 1:2d} | "
        f"Train loss: {avg_train_loss:.4f} | "
        f"Val loss: {val_loss:.4f} | "
        f"Train accuracy: {train_acc:.2%} | "
        f"Val accuracy: {val_accuracy:.2%}"
    )

# 7. Evaluate once on the held-out test set
model.eval()
with torch.no_grad():
    test_predictions = model(X_test_t).argmax(dim=1)
    test_acc = (
        test_predictions == y_test_t
    ).float().mean().item()

print(f"\nFinal test accuracy: {test_acc:.2%}")

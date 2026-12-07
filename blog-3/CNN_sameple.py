
import pickle
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


path = Path("data/MNIST_dataset.pkl")

with path.open("rb") as f:
    data = pickle.load(f, encoding="latin1")

(X_train, y_train), (X_val, y_val), (X_test, y_test) = data

def prepare_images(X):
    return torch.tensor(
        X, dtype=torch.float32
    ).reshape(-1, 1, 28, 28)

X_train_t = prepare_images(X_train)
y_train_t = torch.tensor(y_train, dtype=torch.long)

X_val_t = prepare_images(X_val)
y_val_t = torch.tensor(y_val, dtype=torch.long)

X_test_t = prepare_images(X_test)
y_test_t = torch.tensor(y_test, dtype=torch.long)


# 3. Define the CNN
class MNIST_CNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=16,
            kernel_size=3,
            padding=1,
        )

        self.conv2 = nn.Conv2d(
            in_channels=16,
            out_channels=32,
            kernel_size=3,
            padding=1,
        )

        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(kernel_size=2)

        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.output = nn.Linear(128, 10)

    def forward(self, x):
        x = self.relu(self.conv1(x))  # 1 x 28 x 28 -> 16 x 28 x 28
        x = self.pool(x)              # 16 x 14 x 14

        x = self.relu(self.conv2(x))  # 32 x 14 x 14
        x = self.pool(x)              # 32 x 7 x 7

        x = self.flatten(x)           # 1568 values
        x = self.relu(self.fc1(x))    # 1568 -> 128
        x = self.output(x)            # 128 -> 10

        return x


model = MNIST_CNN()

# 4. Loss function and optimizer
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

# 5. Prepare mini-batches
batch_size = 128

train_loader = DataLoader(
    TensorDataset(X_train_t, y_train_t),
    batch_size=batch_size,
    shuffle=True,
)

# 6. Train and validate
epochs = 30

for epoch in range(epochs):
    model.train()
    total_loss = 0.0

    for images, labels in train_loader:
        logits = model(images)
        loss = loss_fn(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(labels)

    avg_train_loss = total_loss / len(X_train_t)

    model.eval()
    with torch.no_grad():
        train_predictions = model(X_train_t).argmax(dim=1)
        val_logits = model(X_val_t)

        val_loss = loss_fn(val_logits, y_val_t).item()
        val_predictions = val_logits.argmax(dim=1)

        train_acc = (
            train_predictions == y_train_t
        ).float().mean().item()

        val_acc = (
            val_predictions == y_val_t
        ).float().mean().item()

    print(
        f"Epoch {epoch + 1:2d} | "
        f"Train loss: {avg_train_loss:.4f} | "
        f"Val loss: {val_loss:.4f} | "
        f"Train accuracy: {train_acc:.2%} | "
        f"Val accuracy: {val_acc:.2%}"
    )

# 7. Evaluate once on the held-out test set
model.eval()
with torch.no_grad():
    test_predictions = model(X_test_t).argmax(dim=1)
    test_acc = (
        test_predictions == y_test_t
    ).float().mean().item()

print(f"\nFinal test accuracy: {test_acc:.2%}")

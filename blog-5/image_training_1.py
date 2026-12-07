import torch
import torch.nn as nn
from torchvision.models import alexnet, AlexNet_Weights

device = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cpu"
)

model = alexnet(weights=AlexNet_Weights.IMAGENET1K_V1)

model.classifier[6] = nn.Linear(4096, 4)

model = model.to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.001,
    momentum=0.9,
    weight_decay=0.0005
)

def train_cnn(model, train_loader, epochs=5):

    model.train()

    for epoch in range(epochs):

        total_loss = 0

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(
            f"Epoch {epoch+1}, "
            f"Loss: {total_loss / len(train_loader):.4f}"
        )

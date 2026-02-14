import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import transforms
from torchvision.datasets import MNIST
from torch.utils.data import DataLoader

import matplotlib.pyplot as plt


# ===============================
# 1️⃣ DEVICE (CPU / GPU)
# ===============================
# Always keep model and data on same device
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)


# ===============================
# 2️⃣ TRANSFORM
# ===============================
# Convert image to tensor (0-255 → 0-1)
transform = transforms.ToTensor()


# ===============================
# 3️⃣ LOAD DATASET
# ===============================
train_data = MNIST(
    root='data',
    train=True,
    download=True,
    transform=transform
)

test_data = MNIST(
    root='data',
    train=False,
    download=True,
    transform=transform
)


# ===============================
# 4️⃣ DATALOADER
# ===============================
# DataLoader gives batches
train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=64, shuffle=False)


# ===============================
# 5️⃣ MODEL
# ===============================
class DigitModel(nn.Module):
    def __init__(self):
        super().__init__()

        # Linear model needs flattened input (28*28 = 784)
        self.net = nn.Sequential(
            nn.Linear(28*28, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 10)   # 10 output classes (digits 0-9)
        )

    def forward(self, x):
        return self.net(x)


model = DigitModel().to(device)


# ===============================
# 6️⃣ LOSS & OPTIMIZER
# ===============================
# CrossEntropyLoss expects raw outputs (no Softmax)
loss_fn = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)


# ===============================
# 7️⃣ TRAINING LOOP
# ===============================
epochs = 5

for epoch in range(epochs):

    model.train()  # Set model to training mode
    total_loss = 0

    for images, labels in train_loader:

        # 🔥 IMPORTANT: Flatten image for Linear layer
        images = images.view(images.size(0), -1).to(device)
        labels = labels.to(device)

        # 🔥 TRAINING STEPS ORDER (Remember this)
        optimizer.zero_grad()          # 1. Clear old gradients
        outputs = model(images)        # 2. Forward pass
        loss = loss_fn(outputs, labels) # 3. Compute loss
        loss.backward()                # 4. Backpropagation
        optimizer.step()               # 5. Update weights

        total_loss += loss.item()

    print(f"Epoch {epoch+1}/{epochs} | Loss: {total_loss:.2f}")


# ===============================
# 8️⃣ TESTING / EVALUATION
# ===============================
model.eval()  # Evaluation mode

correct = 0
total = 0

# Disable gradient calculation (important)
with torch.no_grad():
    for images, labels in test_loader:

        images = images.view(images.size(0), -1).to(device)
        labels = labels.to(device)

        outputs = model(images)

        # 🔥 Use argmax to get predicted class
        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)


accuracy = 100 * correct / total
print(f"Total Accuracy: {accuracy:.2f}%")


# ===============================
# 9️⃣ SAVE MODEL
# ===============================
torch.save(model.state_dict(), "mnist_model.pth")
print("Model saved as mnist_model.pth")


# ===============================
# 🔟 TEST SINGLE IMAGE
# ===============================
index = 0
image, true_label = test_data[index]

# Show image
plt.imshow(image.squeeze(), cmap="gray")
plt.title(f"Actual Label: {true_label}")
plt.axis('off')
plt.show()

# Flatten and move to device
image_flat = image.view(1, -1).to(device)

with torch.no_grad():
    output = model(image_flat)
    predicted_label = output.argmax(dim=1).item()

print("User picked image index:", index)
print("Actual Label:", true_label)
print("Model Prediction:", predicted_label)

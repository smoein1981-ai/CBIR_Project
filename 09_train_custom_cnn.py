
import os
import sys
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms

# Project path
project_path = r"D:\CBIR_Project"

# Import Custom CNN
sys.path.append(
    os.path.join(project_path, "src", "custom_cnn")
)

from importlib.util import spec_from_file_location, module_from_spec

model_path = os.path.join(
    project_path, "src", "custom_cnn", "08_custom_cnn.py"
)

spec = spec_from_file_location("custom_cnn", model_path)
custom_cnn_module = module_from_spec(spec)
spec.loader.exec_module(custom_cnn_module)

CustomCNN = custom_cnn_module.CustomCNN

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# Load dataset information
csv_path = os.path.join(
    project_path, "results", "tables", "caltech101_splits.csv"
)

df = pd.read_csv(csv_path)

# Image transformation
image_transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])


# Dataset class
class CaltechDataset(Dataset):

    def __init__(self, dataframe):
        self.dataframe = dataframe.reset_index(drop=True)

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):

        row = self.dataframe.iloc[index]

        image_path = os.path.join(
            project_path, row["image_path"]
        )

        image = Image.open(image_path).convert("RGB")
        image = image_transform(image)

        label = int(row["label"])

        return image, label


# Create datasets
train_dataset = CaltechDataset(
    df[df["split"] == "train"]
)

val_dataset = CaltechDataset(
    df[df["split"] == "validation"]
)

# Create DataLoaders
train_loader = DataLoader(
    train_dataset, batch_size=16, shuffle=True
)

val_loader = DataLoader(
    val_dataset, batch_size=16, shuffle=False
)

# Create model
model = CustomCNN(num_classes=101).to(device)

# Loss function and optimizer
criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(), lr=0.001
)

# Training settings
num_epochs = 5

history = []

# Training loop
for epoch in range(num_epochs):

    model.train()

    train_loss = 0
    train_correct = 0
    train_total = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        train_loss += loss.item()

        _, predicted = torch.max(outputs, 1)

        train_total += labels.size(0)
        train_correct += (predicted == labels).sum().item()

    train_accuracy = 100 * train_correct / train_total
    train_loss = train_loss / len(train_loader)

    # Validation
    model.eval()

    val_loss = 0
    val_correct = 0
    val_total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            val_loss += loss.item()

            _, predicted = torch.max(outputs, 1)

            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()

    val_accuracy = 100 * val_correct / val_total
    val_loss = val_loss / len(val_loader)

    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "val_loss": val_loss,
        "val_accuracy": val_accuracy
    })

    print(f"\nEpoch [{epoch + 1}/{num_epochs}]")
    print(f"Train Loss: {train_loss:.4f}")
    print(f"Train Accuracy: {train_accuracy:.2f}%")
    print(f"Validation Loss: {val_loss:.4f}")
    print(f"Validation Accuracy: {val_accuracy:.2f}%")

# Save model
model_dir = os.path.join(project_path, "models")
os.makedirs(model_dir, exist_ok=True)

model_save_path = os.path.join(
    model_dir, "custom_cnn_no_bn.pth"
)

torch.save(model.state_dict(), model_save_path)

# Save training history
history_path = os.path.join(
    project_path, "results", "tables",
    "custom_cnn_no_bn_history.csv"
)

pd.DataFrame(history).to_csv(history_path, index=False)

print("\nTraining completed")
print("Model saved:", model_save_path)
print("History saved:", history_path)

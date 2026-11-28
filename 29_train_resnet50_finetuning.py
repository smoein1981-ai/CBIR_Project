
import os
import copy
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms


# -----------------------------------------
# 1. Project settings
# -----------------------------------------

project_path = r"D:\CBIR_Project"

csv_path = os.path.join(
    project_path,
    "results",
    "tables",
    "caltech101_splits.csv"
)

model_path = os.path.join(
    project_path,
    "models",
    "resnet50_finetuned.pth"
)

history_path = os.path.join(
    project_path,
    "results",
    "tables",
    "resnet50_finetuning_history.csv"
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Device:", device)


# -----------------------------------------
# 2. Image transformations
# -----------------------------------------

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# -----------------------------------------
# 3. Dataset class
# -----------------------------------------

class CaltechDataset(Dataset):

    def __init__(self, dataframe, transform=None):

        self.dataframe = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):

        return len(self.dataframe)

    def __getitem__(self, index):

        image_path = self.dataframe.iloc[index]["image_path"]
        label = self.dataframe.iloc[index]["label"]

        if not os.path.isabs(image_path):
            image_path = os.path.join(project_path, image_path)

        image = Image.open(image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        label = int(label)

        return image, label


# -----------------------------------------
# 4. Load dataset information
# -----------------------------------------

dataframe = pd.read_csv(csv_path)

train_df = dataframe[dataframe["split"] == "train"].copy()
val_df = dataframe[dataframe["split"] == "validation"].copy()

print("\nDataset information:")
print(dataframe["split"].value_counts())

print("\nTraining images:", len(train_df))
print("Validation images:", len(val_df))

num_classes = dataframe["label"].nunique()

print("Number of classes:", num_classes)


# -----------------------------------------
# 5. Create DataLoaders
# -----------------------------------------

train_dataset = CaltechDataset(
    train_df,
    transform=transform
)

val_dataset = CaltechDataset(
    val_df,
    transform=transform
)

train_loader = DataLoader(
    train_dataset,
    batch_size=16,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=16,
    shuffle=False,
    num_workers=0
)


# -----------------------------------------
# 6. Load pretrained ResNet50
# -----------------------------------------

print("\nLoading pretrained ResNet50...")

weights = models.ResNet50_Weights.DEFAULT

model = models.resnet50(weights=weights)

# Replace the final classification layer
input_features = model.fc.in_features

model.fc = nn.Linear(
    input_features,
    num_classes
)

model = model.to(device)


# -----------------------------------------
# 7. Freeze early layers
# -----------------------------------------

for parameter in model.parameters():
    parameter.requires_grad = False

# Unfreeze layer4
for parameter in model.layer4.parameters():
    parameter.requires_grad = True

# Unfreeze final classification layer
for parameter in model.fc.parameters():
    parameter.requires_grad = True

print("\nTrainable layers:")
print("Layer4")
print("Fully Connected Layer")


# -----------------------------------------
# 8. Loss function and optimizer
# -----------------------------------------

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    [
        {"params": model.layer4.parameters()},
        {"params": model.fc.parameters()}
    ],
    lr=0.0001
)

epochs = 3

best_val_loss = float("inf")
best_model_weights = copy.deepcopy(model.state_dict())

history = []


# -----------------------------------------
# 9. Training and validation
# -----------------------------------------

for epoch in range(epochs):

    print(f"\nEpoch [{epoch + 1}/{epochs}]")

    # Training
    model.train()

    # Keep frozen layers in evaluation mode
    model.conv1.eval()
    model.bn1.eval()
    model.layer1.eval()
    model.layer2.eval()
    model.layer3.eval()

    train_loss = 0.0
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

        train_loss += loss.item() * images.size(0)

        _, predicted = torch.max(outputs, 1)

        train_total += labels.size(0)
        train_correct += (predicted == labels).sum().item()

    train_loss = train_loss / train_total

    train_accuracy = 100 * train_correct / train_total

    # Validation
    model.eval()

    val_loss = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            val_loss += loss.item() * images.size(0)

            _, predicted = torch.max(outputs, 1)

            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()

    val_loss = val_loss / val_total

    val_accuracy = 100 * val_correct / val_total

    print(f"Train Loss: {train_loss:.4f}")
    print(f"Train Accuracy: {train_accuracy:.2f}%")

    print(f"Validation Loss: {val_loss:.4f}")
    print(f"Validation Accuracy: {val_accuracy:.2f}%")

    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "val_loss": val_loss,
        "val_accuracy": val_accuracy
    })

    # Save the best model
    if val_loss < best_val_loss:

        best_val_loss = val_loss

        best_model_weights = copy.deepcopy(
            model.state_dict()
        )

        torch.save(
            best_model_weights,
            model_path
        )

        print("Best model saved.")


# -----------------------------------------
# 10. Save training history
# -----------------------------------------

history_df = pd.DataFrame(history)

history_df.to_csv(
    history_path,
    index=False
)

print("\nFine-Tuning completed successfully.")

print("\nBest Validation Loss:", round(best_val_loss, 4))

print("\nModel saved:")
print(model_path)

print("\nTraining history saved:")
print(history_path)

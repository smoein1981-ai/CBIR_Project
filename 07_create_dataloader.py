
import os
import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# Project path
project_path = r"D:\CBIR_Project"

# Load CSV
csv_path = os.path.join(
    project_path, "results", "tables", "caltech101_splits.csv"
)

df = pd.read_csv(csv_path)

# Image transformation
image_transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])


# Custom Dataset
class CaltechDataset(Dataset):

    def __init__(self, dataframe, project_path, transform=None):
        self.dataframe = dataframe.reset_index(drop=True)
        self.project_path = project_path
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):

        row = self.dataframe.iloc[index]

        image_path = os.path.join(
            self.project_path, row["image_path"]
        )

        image = Image.open(image_path).convert("RGB")

        label = int(row["label"])

        if self.transform:
            image = self.transform(image)

        return image, label


# Separate datasets
train_df = df[df["split"] == "train"]
val_df = df[df["split"] == "validation"]
test_df = df[df["split"] == "test"]

# Create Dataset objects
train_dataset = CaltechDataset(
    train_df, project_path, image_transform
)

val_dataset = CaltechDataset(
    val_df, project_path, image_transform
)

test_dataset = CaltechDataset(
    test_df, project_path, image_transform
)

# Create DataLoaders
train_loader = DataLoader(
    train_dataset, batch_size=16, shuffle=True
)

val_loader = DataLoader(
    val_dataset, batch_size=16, shuffle=False
)

test_loader = DataLoader(
    test_dataset, batch_size=16, shuffle=False
)

# Check one batch
images, labels = next(iter(train_loader))

print("DataLoader created successfully")
print("----------------------------------")

print("Train images:", len(train_dataset))
print("Validation images:", len(val_dataset))
print("Test images:", len(test_dataset))

print("\nBatch image shape:", images.shape)
print("Batch label shape:", labels.shape)

print("\nNumber of classes:", len(df["class_name"].unique()))
print("First 10 labels:", labels[:10].tolist())

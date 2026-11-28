
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms


# Project path
project_path = r"D:\CBIR_Project"

# Device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


# Load dataset information
csv_path = os.path.join(
    project_path,
    "results",
    "tables",
    "caltech101_splits.csv"
)

df = pd.read_csv(csv_path)

print("\nDataset information:")
print(df["split"].value_counts())


# Separate database and query
database_df = df[
    df["split"].isin(["train", "validation"])
].reset_index(drop=True)

query_df = df[
    df["split"] == "test"
].reset_index(drop=True)

print("\nDatabase images:", len(database_df))
print("Query images:", len(query_df))


# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# Custom dataset
class CaltechDataset(Dataset):

    def __init__(self, dataframe, transform=None):
        self.dataframe = dataframe
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):

        row = self.dataframe.iloc[index]

        image_path = os.path.join(
            project_path,
            row["image_path"]
        )

        image = Image.open(image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image


# Create datasets
database_dataset = CaltechDataset(
    database_df,
    transform=transform
)

query_dataset = CaltechDataset(
    query_df,
    transform=transform
)


# Create DataLoaders
database_loader = DataLoader(
    database_dataset,
    batch_size=16,
    shuffle=False,
    num_workers=0
)

query_loader = DataLoader(
    query_dataset,
    batch_size=16,
    shuffle=False,
    num_workers=0
)


# Load pretrained MobileNetV3-Large
print("\nLoading pretrained MobileNetV3-Large...")

model = models.mobilenet_v3_large(
    weights=models.MobileNet_V3_Large_Weights.DEFAULT
)

# Remove classification layer
model.classifier = nn.Identity()

model = model.to(device)
model.eval()

print("MobileNetV3-Large loaded successfully.")


# Feature extraction function
def extract_features(data_loader):

    features = []

    with torch.no_grad():

        for images in data_loader:

            images = images.to(device)

            outputs = model(images)

            features.append(
                outputs.cpu().numpy()
            )

    features = np.concatenate(features, axis=0)

    return features


# Extract database features
print("\nExtracting database features...")

database_features = extract_features(database_loader)

print("Database feature shape:", database_features.shape)


# Extract query features
print("\nExtracting query features...")

query_features = extract_features(query_loader)

print("Query feature shape:", query_features.shape)


# Create output directory
output_path = os.path.join(
    project_path,
    "results",
    "embeddings",
    "mobilenetv3"
)

os.makedirs(output_path, exist_ok=True)


# Save embeddings
np.save(
    os.path.join(output_path, "database_embeddings.npy"),
    database_features
)

np.save(
    os.path.join(output_path, "query_embeddings.npy"),
    query_features
)


# Save metadata
database_df.to_csv(
    os.path.join(output_path, "database_metadata.csv"),
    index=False
)

query_df.to_csv(
    os.path.join(output_path, "query_metadata.csv"),
    index=False
)


# Final information
print("\nFeature extraction completed successfully.")

print("Database features:", database_features.shape)
print("Query features:", query_features.shape)

print("\nSaved files in:")
print(output_path)

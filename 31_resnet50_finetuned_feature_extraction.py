
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image

# Project path
project_path = r"D:\CBIR_Project"

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# File paths
csv_path = os.path.join(
    project_path, "results", "tables", "caltech101_splits.csv"
)

model_path = os.path.join(
    project_path, "models", "resnet50_finetuned.pth"
)

output_path = os.path.join(
    project_path, "results", "embeddings", "resnet50_finetuned"
)

os.makedirs(output_path, exist_ok=True)

# Load dataset information
dataframe = pd.read_csv(csv_path)

print("\nDataset information:")
print(dataframe["split"].value_counts())

# Database: train + validation
database_df = dataframe[
    dataframe["split"].isin(["train", "validation"])
].copy()

# Query: test
query_df = dataframe[
    dataframe["split"] == "test"
].copy()

print("\nDatabase images:", len(database_df))
print("Query images:", len(query_df))

# Image transformations
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# Custom Dataset
class CaltechDataset(Dataset):

    def __init__(self, dataframe, transform=None):
        self.dataframe = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):

        row = self.dataframe.iloc[index]

        image_path = row["image_path"]

        # Convert relative path to absolute path
        if not os.path.isabs(image_path):
            image_path = os.path.join(project_path, image_path)

        image = Image.open(image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        class_name = row["class_name"]

        return image, image_path, class_name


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

# Number of classes used during training
num_classes = dataframe["label"].nunique()

# Load ResNet50 architecture
print("\nLoading fine-tuned ResNet50...")

model = models.resnet50(weights=None)

# Create classification layer with 101 outputs
model.fc = nn.Linear(
    model.fc.in_features,
    num_classes
)

# Load trained weights
checkpoint = torch.load(
    model_path,
    map_location=device
)

# Support a plain state_dict or a saved checkpoint dictionary
if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
    checkpoint = checkpoint["model_state_dict"]

model.load_state_dict(checkpoint)

# Replace classification layer with Identity
# ResNet50 will now return 2048-dimensional features
model.fc = nn.Identity()

model = model.to(device)
model.eval()

print("Fine-tuned ResNet50 loaded successfully.")


# Feature extraction function
def extract_features(data_loader):

    all_features = []
    all_paths = []
    all_classes = []

    with torch.no_grad():

        for images, paths, classes in data_loader:

            images = images.to(device)

            features = model(images)

            all_features.append(
                features.cpu().numpy()
            )

            all_paths.extend(paths)
            all_classes.extend(classes)

    all_features = np.concatenate(all_features, axis=0)

    return all_features, all_paths, all_classes


# Extract database features
print("\nExtracting database features...")

database_features, database_paths, database_classes = extract_features(
    database_loader
)

# Extract query features
print("\nExtracting query features...")

query_features, query_paths, query_classes = extract_features(
    query_loader
)

# Save feature vectors
np.save(
    os.path.join(output_path, "database_embeddings.npy"),
    database_features
)

np.save(
    os.path.join(output_path, "query_embeddings.npy"),
    query_features
)

# Save database metadata
database_metadata = pd.DataFrame({
    "image_path": database_paths,
    "class_name": database_classes
})

database_metadata.to_csv(
    os.path.join(output_path, "database_metadata.csv"),
    index=False
)

# Save query metadata
query_metadata = pd.DataFrame({
    "image_path": query_paths,
    "class_name": query_classes
})

query_metadata.to_csv(
    os.path.join(output_path, "query_metadata.csv"),
    index=False
)

# Display results
print("\nFeature extraction completed successfully.")

print("Database feature shape:", database_features.shape)
print("Query feature shape:", query_features.shape)

print("Feature dimension:", database_features.shape[1])

print("\nSaved files:")
print(output_path)


import os
import importlib.util

import numpy as np
import pandas as pd
import torch

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


# ---------------------------------
# 1. Project settings
# ---------------------------------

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
    "custom_cnn_no_bn.pth"
)

embedding_dir = os.path.join(
    project_path,
    "results",
    "embeddings",
    "custom_cnn_no_bn"
)

metadata_dir = os.path.join(
    project_path,
    "results",
    "tables"
)

os.makedirs(embedding_dir, exist_ok=True)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


# ---------------------------------
# 2. Load Custom CNN model
# ---------------------------------

model_file = os.path.join(
    project_path,
    "src",
    "custom_cnn",
    "08_custom_cnn.py"
)

spec = importlib.util.spec_from_file_location(
    "custom_cnn_module",
    model_file
)

cnn_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cnn_module)

CustomCNN = cnn_module.CustomCNN

model = CustomCNN(num_classes=101)

model.load_state_dict(
    torch.load(model_path, map_location=device)
)

model = model.to(device)

model.eval()

print("Trained CNN model loaded successfully.")


# ---------------------------------
# 3. Image transformation
# ---------------------------------

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])


# ---------------------------------
# 4. Create dataset class
# ---------------------------------

class CaltechDataset(Dataset):

    def __init__(self, dataframe, transform=None):

        self.dataframe = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):

        return len(self.dataframe)

    def __getitem__(self, index):

        row = self.dataframe.iloc[index]

        image_path = str(row["image_path"])

        # Handle relative image paths
        if not os.path.isabs(image_path):
            image_path = os.path.join(
                project_path,
                image_path
            )

        image = Image.open(image_path).convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        class_name = row["class_name"]
        label = int(row["label"])

        return image, image_path, class_name, label


# ---------------------------------
# 5. Load dataset split information
# ---------------------------------

data = pd.read_csv(csv_path)

print("\nDataset information:")
print(data["split"].value_counts())


# Database: Train + Validation
database_data = data[
    data["split"].isin(["train", "validation"])
].copy()

# Query: Test
query_data = data[
    data["split"] == "test"
].copy()

print("\nDatabase images:", len(database_data))
print("Query images:", len(query_data))


# ---------------------------------
# 6. Create DataLoaders
# ---------------------------------

database_dataset = CaltechDataset(
    database_data,
    transform=transform
)

query_dataset = CaltechDataset(
    query_data,
    transform=transform
)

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


# ---------------------------------
# 7. Feature extraction function
# ---------------------------------

def extract_features(data_loader):

    all_features = []
    all_paths = []
    all_classes = []
    all_labels = []

    model.eval()

    with torch.no_grad():

        for batch_images, paths, classes, labels in data_loader:

            batch_images = batch_images.to(device)

            features = model.extract_features(batch_images)

            features = features.cpu().numpy()

            all_features.append(features)

            all_paths.extend(paths)
            all_classes.extend(classes)
            all_labels.extend(labels.numpy().tolist())

    all_features = np.concatenate(
        all_features,
        axis=0
    )

    metadata = pd.DataFrame({
        "image_path": all_paths,
        "class_name": all_classes,
        "label": all_labels
    })

    return all_features, metadata


# ---------------------------------
# 8. Extract database features
# ---------------------------------

print("\nExtracting database features...")

database_features, database_metadata = extract_features(
    database_loader
)

print("Database feature shape:", database_features.shape)


# ---------------------------------
# 9. Extract query features
# ---------------------------------

print("\nExtracting query features...")

query_features, query_metadata = extract_features(
    query_loader
)

print("Query feature shape:", query_features.shape)


# ---------------------------------
# 10. Save feature vectors
# ---------------------------------

database_feature_path = os.path.join(
    embedding_dir,
    "database_embeddings.npy"
)

query_feature_path = os.path.join(
    embedding_dir,
    "query_embeddings.npy"
)

np.save(
    database_feature_path,
    database_features
)

np.save(
    query_feature_path,
    query_features
)


# ---------------------------------
# 11. Save image metadata
# ---------------------------------

database_metadata_path = os.path.join(
    metadata_dir,
    "database_metadata.csv"
)

query_metadata_path = os.path.join(
    metadata_dir,
    "query_metadata.csv"
)

database_metadata.to_csv(
    database_metadata_path,
    index=False
)

query_metadata.to_csv(
    query_metadata_path,
    index=False
)


# ---------------------------------
# 12. Final results
# ---------------------------------

print("\nFeature extraction completed successfully.")
print("-------------------------------------------")

print("Database images:", len(database_features))
print("Query images:", len(query_features))

print("Feature dimension:", database_features.shape[1])

print("\nSaved files:")

print(database_feature_path)
print(query_feature_path)

print(database_metadata_path)
print(query_metadata_path)

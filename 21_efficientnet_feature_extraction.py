
import os
import pandas as pd
import numpy as np
import torch

from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image


# ---------------------------------------
# 1. Project settings
# ---------------------------------------

project_path = r"D:\CBIR_Project"

csv_path = os.path.join(
    project_path,
    "results",
    "tables",
    "caltech101_splits.csv"
)

device = torch.device("cpu")

batch_size = 16

print("Device:", device)


# ---------------------------------------
# 2. Image preprocessing
# ---------------------------------------

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ---------------------------------------
# 3. Custom Dataset
# ---------------------------------------

class CaltechDataset(Dataset):

    def __init__(self, dataframe, transform=None):

        self.dataframe = dataframe.reset_index(drop=True)

        self.transform = transform

    def __len__(self):

        return len(self.dataframe)

    def __getitem__(self, index):

        image_path = self.dataframe.loc[
            index,
            "image_path"
        ]

        image = Image.open(
            image_path
        ).convert("RGB")

        if self.transform:

            image = self.transform(image)

        return image


# ---------------------------------------
# 4. Load dataset information
# ---------------------------------------

dataframe = pd.read_csv(csv_path)

database_df = dataframe[
    dataframe["split"].isin(["train", "validation"])
].copy()

query_df = dataframe[
    dataframe["split"] == "test"
].copy()

print("\nDataset information:")

print(
    dataframe["split"].value_counts()
)

print("\nDatabase images:", len(database_df))

print("Query images:", len(query_df))


# ---------------------------------------
# 5. Create DataLoaders
# ---------------------------------------

database_dataset = CaltechDataset(
    database_df,
    transform=transform
)

query_dataset = CaltechDataset(
    query_df,
    transform=transform
)

database_loader = DataLoader(
    database_dataset,
    batch_size=batch_size,
    shuffle=False,
    num_workers=0
)

query_loader = DataLoader(
    query_dataset,
    batch_size=batch_size,
    shuffle=False,
    num_workers=0
)


# ---------------------------------------
# 6. Load pretrained EfficientNet-B0
# ---------------------------------------

print("\nLoading pretrained EfficientNet-B0...")

weights = models.EfficientNet_B0_Weights.DEFAULT

model = models.efficientnet_b0(
    weights=weights
)

# Remove the final classification layer
model.classifier = torch.nn.Identity()

model = model.to(device)

model.eval()

print("EfficientNet-B0 loaded successfully.")


# ---------------------------------------
# 7. Feature extraction function
# ---------------------------------------

def extract_features(data_loader):

    all_features = []

    with torch.no_grad():

        for images in data_loader:

            images = images.to(device)

            features = model(images)

            all_features.append(
                features.cpu().numpy()
            )

    all_features = np.concatenate(
        all_features,
        axis=0
    )

    return all_features


# ---------------------------------------
# 8. Extract database features
# ---------------------------------------

print("\nExtracting database features...")

database_features = extract_features(
    database_loader
)

print(
    "Database feature shape:",
    database_features.shape
)


# ---------------------------------------
# 9. Extract query features
# ---------------------------------------

print("\nExtracting query features...")

query_features = extract_features(
    query_loader
)

print(
    "Query feature shape:",
    query_features.shape
)


# ---------------------------------------
# 10. Save feature vectors
# ---------------------------------------

output_path = os.path.join(
    project_path,
    "results",
    "embeddings",
    "efficientnet"
)

os.makedirs(
    output_path,
    exist_ok=True
)

np.save(
    os.path.join(
        output_path,
        "database_embeddings.npy"
    ),
    database_features
)

np.save(
    os.path.join(
        output_path,
        "query_embeddings.npy"
    ),
    query_features
)


# ---------------------------------------
# 11. Save metadata
# ---------------------------------------

database_df.to_csv(
    os.path.join(
        output_path,
        "database_metadata.csv"
    ),
    index=False
)

query_df.to_csv(
    os.path.join(
        output_path,
        "query_metadata.csv"
    ),
    index=False
)


# ---------------------------------------
# 12. Final results
# ---------------------------------------

print("\nFeature extraction completed successfully.")

print(
    "Database features:",
    database_features.shape
)

print(
    "Query features:",
    query_features.shape
)

print("\nSaved files in:")

print(output_path)

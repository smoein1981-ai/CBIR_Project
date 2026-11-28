
import os
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image
from torchvision import transforms

# Project path
project_path = r"D:\CBIR_Project"

# CSV file
csv_path = os.path.join(
    project_path, "results", "tables", "caltech101_splits.csv"
)

# Load dataset information
df = pd.read_csv(csv_path)

# Image preprocessing
image_transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])

print("Image preprocessing started")

# Select one sample image
sample_path = os.path.join(
    project_path,
    df.iloc[0]["image_path"]
)

# Open image
image = Image.open(sample_path).convert("RGB")

# Apply preprocessing
processed_image = image_transform(image)

# Display image information
print("\nOriginal image size:", image.size)
print("Processed image shape:", processed_image.shape)
print("Minimum pixel value:", processed_image.min().item())
print("Maximum pixel value:", processed_image.max().item())

# Display processed image
plt.imshow(processed_image.permute(1, 2, 0))
plt.title("Preprocessed Image")
plt.axis("off")
plt.show()

print("\nImage preprocessing completed")

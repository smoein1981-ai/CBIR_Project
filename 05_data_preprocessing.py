
import os
import pandas as pd
from sklearn.model_selection import train_test_split

# Project path
project_path = r"D:\CBIR_Project"

# Dataset path
dataset_path = os.path.join(
    project_path, "data", "caltech101", "101_ObjectCategories"
)

# Output path
output_path = os.path.join(
    project_path, "results", "tables", "caltech101_splits.csv"
)

os.makedirs(os.path.dirname(output_path), exist_ok=True)

# Image extensions
image_extensions = (".jpg", ".jpeg", ".png")

# Random seed
random_state = 42

all_data = []

# Get class folders
class_names = sorted(os.listdir(dataset_path))

# Remove BACKGROUND_Google
class_names = [
    name for name in class_names
    if name != "BACKGROUND_Google"
]

print("Number of classes:", len(class_names))

# Process each class
for label, class_name in enumerate(class_names):

    class_path = os.path.join(dataset_path, class_name)

    image_paths = []

    # Find images inside the class folder
    for root, dirs, files in os.walk(class_path):
        for file in files:
            if file.lower().endswith(image_extensions):
                image_paths.append(os.path.join(root, file))

    # Shuffle and split images
    train_images, temp_images = train_test_split(
        image_paths,
        test_size=0.30,
        random_state=random_state
    )

    val_images, test_images = train_test_split(
        temp_images,
        test_size=0.50,
        random_state=random_state
    )

    # Save training images
    for image_path in train_images:
        all_data.append({
            "image_path": os.path.relpath(image_path, project_path),
            "class_name": class_name,
            "label": label,
            "split": "train"
        })

    # Save validation images
    for image_path in val_images:
        all_data.append({
            "image_path": os.path.relpath(image_path, project_path),
            "class_name": class_name,
            "label": label,
            "split": "validation"
        })

    # Save test images
    for image_path in test_images:
        all_data.append({
            "image_path": os.path.relpath(image_path, project_path),
            "class_name": class_name,
            "label": label,
            "split": "test"
        })

    print(
        f"{class_name}: "
        f"Train={len(train_images)}, "
        f"Validation={len(val_images)}, "
        f"Test={len(test_images)}"
    )

# Create DataFrame
df = pd.DataFrame(all_data)

# Save CSV file
df.to_csv(output_path, index=False)

# Show final statistics
print("\n" + "=" * 50)
print("Dataset splitting completed")
print("=" * 50)

print("Total images:", len(df))
print("Total classes:", df["class_name"].nunique())

print("\nImages in each split:")
print(df["split"].value_counts())

print("\nImages per split and class:")
print(pd.crosstab(df["split"], df["class_name"]).iloc[:, :5])

print("\nCSV saved:", output_path)

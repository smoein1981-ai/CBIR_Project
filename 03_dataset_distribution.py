
import os
import pandas as pd
import matplotlib.pyplot as plt
# Main project directory
project_path = r"D:\CBIR_Project"

# Dataset paths
caltech_path = os.path.join(
    project_path, "data", "caltech101",
    "101_ObjectCategories"
)

lfw_path = os.path.join(
    project_path, "data", "lfw",
    "lfw-deepfunneled", "lfw-deepfunneled"
)


lfw_path = os.path.join(
    project_path, "data", "lfw",
    "lfw-deepfunneled", "lfw-deepfunneled"
)

# Output directories
table_path = os.path.join(project_path, "results", "tables")
figure_path = os.path.join(project_path, "results", "figures")

os.makedirs(table_path, exist_ok=True)
os.makedirs(figure_path, exist_ok=True)

# Image formats
image_formats = (".jpg", ".jpeg", ".png")


# Count images in each folder
def get_image_counts(dataset_path):

    data = []

    for folder in sorted(os.listdir(dataset_path)):

        folder_path = os.path.join(dataset_path, folder)

        if os.path.isdir(folder_path):

            image_count = 0

            for file in os.listdir(folder_path):

                if file.lower().endswith(image_formats):
                    image_count += 1

            if image_count > 0:
                data.append({
                    "Class": folder,
                    "Image_Count": image_count
                })

    return pd.DataFrame(data)


# Save CSV and plot top 20 folders
def analyze_dataset(dataset_name, dataset_path):

    print("\nProcessing:", dataset_name)

    if not os.path.exists(dataset_path):
        print("Dataset folder not found!")
        return

    # Get image distribution
    df = get_image_counts(dataset_path)

    # Sort by image count
    df = df.sort_values(
        by="Image_Count",
        ascending=False
    )

    # Save CSV file
    csv_file = os.path.join(
        table_path,
        dataset_name + "_distribution.csv"
    )

    df.to_csv(csv_file, index=False)

    print("CSV saved:", csv_file)
    print("Total folders:", len(df))
    print("Total images:", df["Image_Count"].sum())

    # Select top 20 folders
    top_20 = df.head(20)

    # Draw bar chart
    plt.figure(figsize=(12, 6))

    plt.bar(
        top_20["Class"],
        top_20["Image_Count"]
    )

    plt.title(dataset_name + " - Top 20 Image Distribution")
    plt.xlabel("Class / Person")
    plt.ylabel("Number of Images")

    plt.xticks(rotation=70)
    plt.tight_layout()

    # Save chart
    chart_file = os.path.join(
        figure_path,
        dataset_name + "_distribution.png"
    )

    plt.savefig(chart_file, dpi=300)
    plt.close()

    print("Chart saved:", chart_file)


# Main program
analyze_dataset("caltech101", caltech_path)
analyze_dataset("lfw", lfw_path)

print("\nDataset analysis completed.")

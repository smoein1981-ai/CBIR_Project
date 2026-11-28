
import os
import pandas as pd
import matplotlib.pyplot as plt

# Project path
project_path = r"D:\CBIR_Project"

# LFW dataset path
lfw_path = os.path.join(
    project_path,
    "data",
    "lfw",
    "lfw-deepfunneled",
    "lfw-deepfunneled"
)

# Output folders
tables_path = os.path.join(
    project_path,
    "results",
    "tables"
)

figures_path = os.path.join(
    project_path,
    "results",
    "figures"
)

os.makedirs(tables_path, exist_ok=True)
os.makedirs(figures_path, exist_ok=True)

# Check dataset path
if not os.path.exists(lfw_path):
    raise FileNotFoundError(
        f"LFW dataset not found: {lfw_path}"
    )

# Collect image information
image_data = []

for person_name in sorted(os.listdir(lfw_path)):

    person_path = os.path.join(
        lfw_path,
        person_name
    )

    if not os.path.isdir(person_path):
        continue

    for image_name in sorted(os.listdir(person_path)):

        if image_name.lower().endswith(
            (".jpg", ".jpeg", ".png")
        ):

            image_path = os.path.join(
                person_path,
                image_name
            )

            image_data.append({
                "person_name": person_name,
                "image_name": image_name,
                "image_path": image_path
            })

# Create DataFrame
df = pd.DataFrame(image_data)

if df.empty:
    raise ValueError("No images found in LFW dataset.")

# Calculate number of images per person
person_counts = (
    df.groupby("person_name")
    .size()
    .reset_index(name="image_count")
)

# Dataset statistics
total_images = len(df)
total_people = df["person_name"].nunique()

people_with_multiple_images = (
    person_counts["image_count"] >= 2
).sum()

people_with_one_image = (
    person_counts["image_count"] == 1
).sum()

print("\nLFW Dataset Information")
print("-----------------------")

print("Total images:", total_images)
print("Total people:", total_people)

print(
    "People with one image:",
    people_with_one_image
)

print(
    "People with multiple images:",
    people_with_multiple_images
)

print(
    "Average images per person:",
    round(total_images / total_people, 2)
)

print("\nImage count statistics:")
print(person_counts["image_count"].describe())

# Save image metadata
metadata_file = os.path.join(
    tables_path,
    "lfw_metadata.csv"
)

df.to_csv(
    metadata_file,
    index=False
)

# Save person distribution
distribution_file = os.path.join(
    tables_path,
    "lfw_person_distribution.csv"
)

person_counts.to_csv(
    distribution_file,
    index=False
)

# Sort people by number of images
top_people = person_counts.sort_values(
    by="image_count",
    ascending=False
).head(20)

print("\nTop 20 people by image count:")
print(top_people.to_string(index=False))

# Plot top 20 people
plt.figure(figsize=(12, 7))

plt.bar(
    top_people["person_name"],
    top_people["image_count"]
)

plt.title("Top 20 People in LFW Dataset")
plt.xlabel("Person")
plt.ylabel("Number of Images")
plt.xticks(rotation=75, ha="right")
plt.tight_layout()

chart_file = os.path.join(
    figures_path,
    "lfw_top20_people.png"
)

plt.savefig(
    chart_file,
    dpi=300
)

plt.close()

# Plot image count distribution
plt.figure(figsize=(10, 6))

plt.hist(
    person_counts["image_count"],
    bins=30
)

plt.title("LFW Images per Person Distribution")
plt.xlabel("Number of Images per Person")
plt.ylabel("Number of People")
plt.tight_layout()

histogram_file = os.path.join(
    figures_path,
    "lfw_images_per_person_distribution.png"
)

plt.savefig(
    histogram_file,
    dpi=300
)

plt.close()

# Print saved files
print("\nSaved files:")
print(metadata_file)
print(distribution_file)
print(chart_file)
print(histogram_file)

print("\nLFW dataset inspection completed successfully.")


import os
from PIL import Image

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

# Image formats
image_formats = (".jpg", ".jpeg", ".png")


# Check images in a dataset
def check_images(dataset_name, dataset_path):

    print("\n" + "=" * 50)
    print("Dataset:", dataset_name)
    print("=" * 50)

    total_images = 0
    valid_images = 0
    damaged_images = 0
    image_sizes = {}

    for root, dirs, files in os.walk(dataset_path):

        for file in files:

            if file.lower().endswith(image_formats):

                total_images += 1

                image_path = os.path.join(root, file)

                try:
                    with Image.open(image_path) as image:

                        image.verify()

                    with Image.open(image_path) as image:

                        size = image.size

                    valid_images += 1

                    if size in image_sizes:
                        image_sizes[size] += 1
                    else:
                        image_sizes[size] = 1

                except Exception:
                    damaged_images += 1

    print("Total images:", total_images)
    print("Valid images:", valid_images)
    print("Damaged images:", damaged_images)

    print("\nMost common image sizes:")

    sorted_sizes = sorted(
        image_sizes.items(),
        key=lambda item: item[1],
        reverse=True
    )

    for size, count in sorted_sizes[:10]:

        print(size, "-", count, "images")


# Main program
check_images("Caltech-101", caltech_path)
check_images("LFW", lfw_path)

print("\nImage quality check completed.")

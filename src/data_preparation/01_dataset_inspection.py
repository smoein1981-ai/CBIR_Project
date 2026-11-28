
import os

# Project main directory
project_path = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

# Dataset paths
caltech_path = os.path.join(
    project_path, "data", "caltech101"
)

lfw_path = os.path.join(
    project_path, "data", "lfw"
)

# Image formats
image_formats = (".jpg", ".jpeg", ".png")
print("Caltech path:", caltech_path)
print("LFW path:", lfw_path)
# Function to count images in a dataset
def count_images(dataset_path):

    total_images = 0

    for root, dirs, files in os.walk(dataset_path):

        for file in files:

            if file.lower().endswith(image_formats):
                total_images += 1

    return total_images


# Function to show dataset information
def show_dataset_info(dataset_name, dataset_path):

    print("\nDataset:", dataset_name)
    print("-" * 40)

    if not os.path.exists(dataset_path):
        print("Dataset folder not found!")
        return

    total_images = count_images(dataset_path)

    print("Dataset path:", dataset_path)
    print("Total images:", total_images)

    # Show first five image paths
    print("\nSample images:")

    sample_count = 0

    for root, dirs, files in os.walk(dataset_path):

        for file in files:

            if file.lower().endswith(image_formats):

                print(os.path.join(root, file))

                sample_count += 1

                if sample_count == 5:
                    return


# Main program
show_dataset_info("Caltech-101", caltech_path)
show_dataset_info("LFW", lfw_path)

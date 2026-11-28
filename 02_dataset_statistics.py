
import os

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


# Count images in a folder
def count_images(folder_path):

    image_count = 0

    for file in os.listdir(folder_path):

        file_path = os.path.join(folder_path, file)

        if os.path.isfile(file_path):
            if file.lower().endswith(image_formats):
                image_count += 1

    return image_count


# Calculate dataset statistics
def dataset_statistics(dataset_name, dataset_path):

    print("\n" + "=" * 50)
    print("Dataset:", dataset_name)
    print("=" * 50)

    if not os.path.exists(dataset_path):
        print("Dataset folder not found!")
        return

    image_counts = []

    for folder in sorted(os.listdir(dataset_path)):

        folder_path = os.path.join(dataset_path, folder)

        if os.path.isdir(folder_path):

            number_of_images = count_images(folder_path)

            if number_of_images > 0:
                image_counts.append((folder, number_of_images))

    total_images = sum(count for name, count in image_counts)

    if len(image_counts) > 0:
        average_images = total_images / len(image_counts)
    else:
        average_images = 0

    print("Number of classes/people:", len(image_counts))
    print("Total images:", total_images)
    print("Average images:", round(average_images, 2))

    if image_counts:

        largest_class = max(image_counts, key=lambda item: item[1])
        smallest_class = min(image_counts, key=lambda item: item[1])

        print("\nMost images:")
        print(largest_class[0], "-", largest_class[1])

        print("\nFewest images:")
        print(smallest_class[0], "-", smallest_class[1])

        print("\nFirst 10 classes/people:")

        for name, count in image_counts[:10]:
            print(name, "-", count)


# Main program
print("Project path:", project_path)
print("Caltech path:", caltech_path)
print("LFW path:", lfw_path)

dataset_statistics("Caltech-101", caltech_path)
dataset_statistics("LFW", lfw_path)

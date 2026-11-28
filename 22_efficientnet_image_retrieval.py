
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics.pairwise import euclidean_distances


# ----------------------------------
# 1. Project paths
# ----------------------------------

project_path = r"D:\CBIR_Project"

embedding_path = os.path.join(
    project_path, "results", "embeddings", "efficientnet"
)

figure_path = os.path.join(
    project_path, "results", "figures"
)

os.makedirs(figure_path, exist_ok=True)


# ----------------------------------
# 2. Load features and metadata
# ----------------------------------

database_features = np.load(
    os.path.join(embedding_path, "database_embeddings.npy")
)

query_features = np.load(
    os.path.join(embedding_path, "query_embeddings.npy")
)

database_metadata = pd.read_csv(
    os.path.join(embedding_path, "database_metadata.csv")
)

query_metadata = pd.read_csv(
    os.path.join(embedding_path, "query_metadata.csv")
)

print("Database shape:", database_features.shape)
print("Query shape:", query_features.shape)


# ----------------------------------
# 3. Select query image
# ----------------------------------

query_index = 0

query_vector = query_features[query_index]

query_info = query_metadata.iloc[query_index]

query_image_path = query_info["image_path"]
query_class = query_info["class_name"]

print("\nQuery class:", query_class)
print("Query image:", query_image_path)


# ----------------------------------
# 4. Cosine Similarity
# ----------------------------------

print("\nCalculating Cosine Similarity...")

cosine_scores = cosine_similarity(
    query_vector.reshape(1, -1),
    database_features
)[0]

cosine_indices = np.argsort(cosine_scores)[::-1][:10]

print("Cosine Similarity completed.")


# ----------------------------------
# 5. Euclidean Distance
# ----------------------------------

print("\nCalculating Euclidean Distance...")

euclidean_scores = euclidean_distances(
    query_vector.reshape(1, -1),
    database_features
)[0]

euclidean_indices = np.argsort(euclidean_scores)[:10]

print("Euclidean Distance completed.")


# ----------------------------------
# 6. Display Cosine Similarity Results
# ----------------------------------

print("\nTop 10 Results - Cosine Similarity")

plt.figure(figsize=(18, 7))

plt.subplot(2, 6, 1)

query_image = Image.open(query_image_path).convert("RGB")

plt.imshow(query_image)
plt.title("Query Image")
plt.axis("off")

for i, index in enumerate(cosine_indices):

    image_path = database_metadata.iloc[index]["image_path"]
    class_name = database_metadata.iloc[index]["class_name"]
    score = cosine_scores[index]

    print(
        f"{i + 1}. Class: {class_name}, "
        f"Similarity: {score:.4f}"
    )

    image = Image.open(image_path).convert("RGB")

    plt.subplot(2, 6, i + 2)
    plt.imshow(image)

    plt.title(
        f"{class_name}\n{score:.4f}",
        fontsize=9
    )

    plt.axis("off")

plt.suptitle(
    "EfficientNet-B0 - Cosine Similarity",
    fontsize=15
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        figure_path,
        "efficientnet_retrieval_cosine_similarity.png"
    ),
    dpi=300
)

plt.show()


# ----------------------------------
# 7. Display Euclidean Distance Results
# ----------------------------------

print("\nTop 10 Results - Euclidean Distance")

plt.figure(figsize=(18, 7))

plt.subplot(2, 6, 1)

plt.imshow(query_image)
plt.title("Query Image")
plt.axis("off")

for i, index in enumerate(euclidean_indices):

    image_path = database_metadata.iloc[index]["image_path"]
    class_name = database_metadata.iloc[index]["class_name"]
    score = euclidean_scores[index]

    print(
        f"{i + 1}. Class: {class_name}, "
        f"Distance: {score:.4f}"
    )

    image = Image.open(image_path).convert("RGB")

    plt.subplot(2, 6, i + 2)
    plt.imshow(image)

    plt.title(
        f"{class_name}\n{score:.4f}",
        fontsize=9
    )

    plt.axis("off")

plt.suptitle(
    "EfficientNet-B0 - Euclidean Distance",
    fontsize=15
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        figure_path,
        "efficientnet_retrieval_euclidean_distance.png"
    ),
    dpi=300
)

plt.show()


print("\nImage retrieval completed successfully.")

print("\nFigures saved in:")
print(figure_path)

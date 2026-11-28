
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import pairwise_distances


# Project path
project_path = r"D:\CBIR_Project"

# Input paths
embedding_path = os.path.join(
    project_path,
    "results",
    "embeddings",
    "resnet50_finetuned"
)

# Load embeddings
database_features = np.load(
    os.path.join(embedding_path, "database_embeddings.npy")
)

query_features = np.load(
    os.path.join(embedding_path, "query_embeddings.npy")
)

# Load metadata
database_metadata = pd.read_csv(
    os.path.join(embedding_path, "database_metadata.csv")
)

query_metadata = pd.read_csv(
    os.path.join(embedding_path, "query_metadata.csv")
)

print("Database shape:", database_features.shape)
print("Query shape:", query_features.shape)

# Select query image
query_index = 0

query_feature = query_features[query_index].reshape(1, -1)

query_row = query_metadata.iloc[query_index]

query_image_path = query_row["image_path"]
query_class = query_row["class_name"]

print("\nQuery class:", query_class)
print("Query image:", query_image_path)


# Calculate Cosine Similarity
print("\nCalculating Cosine Similarity...")

cosine_scores = cosine_similarity(
    query_feature,
    database_features
)[0]

# Higher cosine similarity means more similar
cosine_indices = np.argsort(cosine_scores)[::-1]


# Calculate Euclidean Distance
print("Calculating Euclidean Distance...")

euclidean_scores = pairwise_distances(
    query_feature,
    database_features,
    metric="euclidean"
)[0]

# Lower Euclidean distance means more similar
euclidean_indices = np.argsort(euclidean_scores)


# Display retrieval results
def show_results(indices, scores, method, score_name, reverse=False):

    top_indices = indices[:10]

    plt.figure(figsize=(15, 6))

    # Display query image
    plt.subplot(2, 6, 1)

    image = Image.open(query_image_path).convert("RGB")

    plt.imshow(image)
    plt.title("Query Image\n" + query_class)
    plt.axis("off")

    print("\n" + method + " - Top 10 Results:")

    for rank, index in enumerate(top_indices, start=1):

        row = database_metadata.iloc[index]

        image_path = row["image_path"]
        class_name = row["class_name"]

        score = scores[index]

        print(
            rank,
            class_name,
            score
        )

        plt.subplot(2, 6, rank + 1)

        image = Image.open(image_path).convert("RGB")

        plt.imshow(image)

        plt.title(
            f"Rank {rank}\n{class_name}\n{score:.4f}"
        )

        plt.axis("off")

    plt.suptitle(
        "ResNet50 Fine-Tuned - " + method,
        fontsize=14
    )

    plt.tight_layout()

    # Save figure
    figures_path = os.path.join(
        project_path,
        "results",
        "figures"
    )

    os.makedirs(figures_path, exist_ok=True)

    filename = (
        "resnet50_finetuned_retrieval_"
        + method.lower().replace(" ", "_")
        + ".png"
    )

    save_path = os.path.join(figures_path, filename)

    plt.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight"
    )

    print("Chart saved:", save_path)

    plt.show()


# Cosine Similarity results
show_results(
    cosine_indices,
    cosine_scores,
    "Cosine Similarity",
    "Similarity"
)

# Euclidean Distance results
show_results(
    euclidean_indices,
    euclidean_scores,
    "Euclidean Distance",
    "Distance"
)

print("\nImage retrieval completed successfully.")

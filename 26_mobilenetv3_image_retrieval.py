
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import pairwise_distances


# Project path
project_path = r"D:\CBIR_Project"

# Load embeddings
embedding_path = os.path.join(
    project_path,
    "results",
    "embeddings",
    "mobilenetv3"
)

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


# Select query image
query_index = 0

query_vector = query_features[query_index]

query_class = query_metadata.iloc[
    query_index
]["class_name"]

query_path = os.path.join(
    project_path,
    query_metadata.iloc[query_index]["image_path"]
)

print("\nQuery class:", query_class)
print("Query image:", query_path)


# Calculate Cosine Similarity
print("\nCalculating Cosine Similarity...")

cosine_scores = cosine_similarity(
    query_vector.reshape(1, -1),
    database_features
)[0]

cosine_indices = np.argsort(cosine_scores)[::-1][:10]

print("Cosine Similarity completed.")


# Calculate Euclidean Distance
print("\nCalculating Euclidean Distance...")

euclidean_scores = pairwise_distances(
    query_vector.reshape(1, -1),
    database_features,
    metric="euclidean"
)[0]

euclidean_indices = np.argsort(euclidean_scores)[:10]

print("Euclidean Distance completed.")


# Display results
def display_results(indices, scores, metric_name):

    fig, axes = plt.subplots(
        1, 11,
        figsize=(22, 4)
    )

    # Query image
    query_image = Image.open(query_path).convert("RGB")

    axes[0].imshow(query_image)
    axes[0].set_title("Query\n" + query_class)
    axes[0].axis("off")

    print(f"\nTop 10 Results - {metric_name}")

    for rank, index in enumerate(indices):

        row = database_metadata.iloc[index]

        image_path = os.path.join(
            project_path,
            row["image_path"]
        )

        image = Image.open(image_path).convert("RGB")

        axes[rank + 1].imshow(image)

        score = scores[index]

        if metric_name == "Cosine Similarity":
            score_text = f"Similarity: {score:.4f}"
        else:
            score_text = f"Distance: {score:.4f}"

        axes[rank + 1].set_title(
            f"Rank {rank + 1}\n{row['class_name']}\n{score_text}",
            fontsize=8
        )

        axes[rank + 1].axis("off")

        print(
            f"{rank + 1}. Class: {row['class_name']}, "
            f"{score_text}"
        )

    plt.tight_layout()

    output_path = os.path.join(
        project_path,
        "results",
        "figures",
        f"mobilenetv3_retrieval_{metric_name.lower().replace(' ', '_')}.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close()

    print("\nFigure saved:", output_path)


# Display Cosine results
display_results(
    cosine_indices,
    cosine_scores,
    "Cosine Similarity"
)


# Display Euclidean results
display_results(
    euclidean_indices,
    euclidean_scores,
    "Euclidean Distance"
)


print("\nImage retrieval completed successfully.")


import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import pairwise_distances


# ---------------------------------
# 1. Project settings
# ---------------------------------

project_path = r"D:\CBIR_Project"

embedding_dir = os.path.join(
    project_path,
    "results",
    "embeddings",
    "custom_cnn_no_bn"
)

database_features_path = os.path.join(
    embedding_dir,
    "database_embeddings.npy"
)

query_features_path = os.path.join(
    embedding_dir,
    "query_embeddings.npy"
)

database_metadata_path = os.path.join(
    project_path,
    "results",
    "tables",
    "database_metadata.csv"
)

query_metadata_path = os.path.join(
    project_path,
    "results",
    "tables",
    "query_metadata.csv"
)

# Number of retrieved images
top_k = 10

# Select a query image
query_index = 0


# ---------------------------------
# 2. Load saved features and metadata
# ---------------------------------

database_features = np.load(
    database_features_path
)

query_features = np.load(
    query_features_path
)

database_metadata = pd.read_csv(
    database_metadata_path
)

query_metadata = pd.read_csv(
    query_metadata_path
)

print("Features loaded successfully.")

print("Database shape:", database_features.shape)
print("Query shape:", query_features.shape)


# ---------------------------------
# 3. Select query image
# ---------------------------------

query_vector = query_features[
    query_index
].reshape(1, -1)

query_info = query_metadata.iloc[
    query_index
]

query_image_path = query_info["image_path"]

print("\nQuery image:")
print("Image path:", query_image_path)
print("Class:", query_info["class_name"])


# ---------------------------------
# 4. Calculate Cosine Similarity
# ---------------------------------

cosine_scores = cosine_similarity(
    query_vector,
    database_features
)[0]

# Higher cosine similarity means more similar
cosine_indices = np.argsort(
    cosine_scores
)[::-1][:top_k]


# ---------------------------------
# 5. Calculate Euclidean Distance
# ---------------------------------

euclidean_scores = pairwise_distances(
    query_vector,
    database_features,
    metric="euclidean"
)[0]

# Lower Euclidean distance means more similar
euclidean_indices = np.argsort(
    euclidean_scores
)[:top_k]


# ---------------------------------
# 6. Display query and results
# ---------------------------------

def show_results(
    query_path,
    database_info,
    indices,
    scores,
    method_name,
    score_name
):

    plt.figure(figsize=(16, 7))

    # Display query image
    plt.subplot(3, 4, 1)

    query_image = Image.open(
        query_path
    ).convert("RGB")

    plt.imshow(query_image)

    plt.title("Query Image")
    plt.axis("off")

    # Display retrieved images
    for rank, database_index in enumerate(indices):

        image_path = database_info.iloc[
            database_index
        ]["image_path"]

        image = Image.open(
            image_path
        ).convert("RGB")

        plt.subplot(3, 4, rank + 2)

        plt.imshow(image)

        plt.title(
            f"Rank {rank + 1}\n"
            f"{score_name}: {scores[database_index]:.4f}"
        )

        plt.axis("off")

    plt.suptitle(
        f"Image Retrieval using {method_name}",
        fontsize=16
    )

    plt.tight_layout()

    output_path = os.path.join(
        project_path,
        "results",
        "figures",
        f"retrieval_{method_name.lower().replace(' ', '_')}.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    print("\nSaved:", output_path)


# ---------------------------------
# 7. Show Cosine Similarity results
# ---------------------------------

show_results(
    query_image_path,
    database_metadata,
    cosine_indices,
    cosine_scores,
    "Cosine Similarity",
    "Similarity"
)


# ---------------------------------
# 8. Show Euclidean Distance results
# ---------------------------------

show_results(
    query_image_path,
    database_metadata,
    euclidean_indices,
    euclidean_scores,
    "Euclidean Distance",
    "Distance"
)


# ---------------------------------
# 9. Print retrieval results
# ---------------------------------

print("\nCosine Similarity Results")
print("-------------------------")

for rank, index in enumerate(cosine_indices):

    row = database_metadata.iloc[index]

    print(
        f"Rank {rank + 1}: "
        f"{row['class_name']} | "
        f"Similarity: {cosine_scores[index]:.4f}"
    )


print("\nEuclidean Distance Results")
print("--------------------------")

for rank, index in enumerate(euclidean_indices):

    row = database_metadata.iloc[index]

    print(
        f"Rank {rank + 1}: "
        f"{row['class_name']} | "
        f"Distance: {euclidean_scores[index]:.4f}"
    )


print("\nImage retrieval completed successfully.")

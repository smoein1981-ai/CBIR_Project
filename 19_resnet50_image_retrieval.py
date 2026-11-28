
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import pairwise_distances


# ---------------------------------------
# 1. Project settings
# ---------------------------------------

project_path = r"D:\CBIR_Project"

embedding_path = os.path.join(
    project_path,
    "results",
    "embeddings",
    "resnet50"
)

figure_path = os.path.join(
    project_path,
    "results",
    "figures"
)

os.makedirs(figure_path, exist_ok=True)

# Number of retrieved images
top_k = 10

# Same query index as Custom CNN experiment
query_index = 0


# ---------------------------------------
# 2. Load feature vectors
# ---------------------------------------

database_features = np.load(
    os.path.join(
        embedding_path,
        "database_embeddings.npy"
    )
)

query_features = np.load(
    os.path.join(
        embedding_path,
        "query_embeddings.npy"
    )
)

print("Data loaded successfully.")

print("Database:", database_features.shape)
print("Queries:", query_features.shape)


# ---------------------------------------
# 3. Load metadata
# ---------------------------------------

database_metadata = pd.read_csv(
    os.path.join(
        embedding_path,
        "database_metadata.csv"
    )
)

query_metadata = pd.read_csv(
    os.path.join(
        embedding_path,
        "query_metadata.csv"
    )
)


# ---------------------------------------
# 4. Select query image
# ---------------------------------------

query_feature = query_features[
    query_index
].reshape(1, -1)

query_path = query_metadata.loc[
    query_index,
    "image_path"
]

query_class = query_metadata.loc[
    query_index,
    "class_name"
]

print("\nQuery information:")
print("Query index:", query_index)
print("Query class:", query_class)
print("Query path:", query_path)


# ---------------------------------------
# 5. Calculate Cosine Similarity
# ---------------------------------------

print("\nCalculating Cosine Similarity...")

cosine_scores = cosine_similarity(
    query_feature,
    database_features
)[0]

cosine_indices = np.argsort(
    cosine_scores
)[::-1][:top_k]

print("Cosine Similarity completed.")


# ---------------------------------------
# 6. Calculate Euclidean Distance
# ---------------------------------------

print("\nCalculating Euclidean Distance...")

euclidean_scores = pairwise_distances(
    query_feature,
    database_features,
    metric="euclidean"
)[0]

euclidean_indices = np.argsort(
    euclidean_scores
)[:top_k]

print("Euclidean Distance completed.")


# ---------------------------------------
# 7. Display retrieval results
# ---------------------------------------

def show_results(
    query_path,
    database_metadata,
    indices,
    scores,
    metric_name,
    ascending=False
):

    fig, axes = plt.subplots(
        2,
        6,
        figsize=(20, 8)
    )

    axes = axes.flatten()

    # Display query image
    query_image = Image.open(
        query_path
    ).convert("RGB")

    axes[0].imshow(query_image)

    axes[0].set_title(
        "Query Image",
        fontsize=11
    )

    axes[0].axis("off")

    # Display retrieved images
    for rank, database_index in enumerate(
        indices,
        start=1
    ):

        image_path = database_metadata.loc[
            database_index,
            "image_path"
        ]

        image_class = database_metadata.loc[
            database_index,
            "class_name"
        ]

        image = Image.open(
            image_path
        ).convert("RGB")

        axes[rank].imshow(image)

        score = scores[database_index]

        axes[rank].set_title(
            f"Rank {rank}\n"
            f"Class: {image_class}\n"
            f"Score: {score:.4f}",
            fontsize=9
        )

        axes[rank].axis("off")

    # Hide unused subplot
    axes[11].axis("off")

    fig.suptitle(
        f"ResNet50 - {metric_name}",
        fontsize=16
    )

    plt.tight_layout()

    output_file = os.path.join(
        figure_path,
        f"resnet50_retrieval_{metric_name.lower().replace(' ', '_')}.png"
    )

    plt.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    print("\nSaved figure:", output_file)


# ---------------------------------------
# 8. Show Cosine Similarity results
# ---------------------------------------

print("\nCosine Similarity Top 10:")

for rank, index in enumerate(
    cosine_indices,
    start=1
):

    print(
        f"Rank {rank}: "
        f"Class = {database_metadata.loc[index, 'class_name']}, "
        f"Score = {cosine_scores[index]:.4f}"
    )

show_results(
    query_path,
    database_metadata,
    cosine_indices,
    cosine_scores,
    "Cosine Similarity"
)


# ---------------------------------------
# 9. Show Euclidean Distance results
# ---------------------------------------

print("\nEuclidean Distance Top 10:")

for rank, index in enumerate(
    euclidean_indices,
    start=1
):

    print(
        f"Rank {rank}: "
        f"Class = {database_metadata.loc[index, 'class_name']}, "
        f"Distance = {euclidean_scores[index]:.4f}"
    )

show_results(
    query_path,
    database_metadata,
    euclidean_indices,
    euclidean_scores,
    "Euclidean Distance",
    ascending=True
)


# ---------------------------------------
# 10. Final message
# ---------------------------------------

print("\nResNet50 image retrieval completed successfully.")

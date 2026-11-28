
import os
import numpy as np
import pandas as pd

from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import pairwise_distances


# Project path
project_path = r"D:\CBIR_Project"

# Embedding path
embedding_path = os.path.join(
    project_path,
    "results",
    "embeddings",
    "resnet50_finetuned"
)

# Output path
output_path = os.path.join(
    project_path,
    "results",
    "tables"
)

os.makedirs(output_path, exist_ok=True)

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

print("Database:", database_features.shape)
print("Queries:", query_features.shape)

# K values
k_values = [1, 5, 10]

results = []

# Evaluate both methods
methods = ["Cosine Similarity", "Euclidean Distance"]

for method in methods:

    print("\nEvaluating:", method)

    details = []

    for query_index in range(len(query_features)):

        query_feature = query_features[
            query_index
        ].reshape(1, -1)

        query_class = query_metadata.iloc[
            query_index
        ]["class_name"]

        # Calculate similarity or distance
        if method == "Cosine Similarity":

            scores = cosine_similarity(
                query_feature,
                database_features
            )[0]

            sorted_indices = np.argsort(scores)[::-1]

        else:

            scores = pairwise_distances(
                query_feature,
                database_features,
                metric="euclidean"
            )[0]

            sorted_indices = np.argsort(scores)

        # Relevant images
        relevant = (
            database_metadata["class_name"].values == query_class
        )

        total_relevant = np.sum(relevant)

        for k in k_values:

            top_indices = sorted_indices[:k]

            retrieved_relevant = relevant[top_indices]

            relevant_count = np.sum(retrieved_relevant)

            precision = relevant_count / k

            recall = relevant_count / total_relevant

            # Average Precision at K
            cumulative_relevant = np.cumsum(
                retrieved_relevant
            )

            precision_at_positions = (
                cumulative_relevant /
                np.arange(1, k + 1)
            )

            average_precision = np.sum(
                precision_at_positions * retrieved_relevant
            ) / min(total_relevant, k)

            details.append({
                "query_index": query_index,
                "query_class": query_class,
                "method": method,
                "K": k,
                "Precision@K": precision,
                "Recall@K": recall,
                "AP@K": average_precision
            })

    details_df = pd.DataFrame(details)

    for k in k_values:

        subset = details_df[
            details_df["K"] == k
        ]

        results.append({
            "method": method,
            "K": k,
            "Precision@K": subset["Precision@K"].mean(),
            "Recall@K": subset["Recall@K"].mean(),
            "mAP@K": subset["AP@K"].mean()
        })


# Save detailed results
details_path = os.path.join(
    output_path,
    "resnet50_finetuned_evaluation_details.csv"
)

details_df = pd.DataFrame(details)

# Note: details_df currently contains the last method only.
# Recalculate and collect details for both methods.
all_details = []

for method in methods:

    if method == "Cosine Similarity":
        score_matrix = cosine_similarity(
            query_features,
            database_features
        )
    else:
        score_matrix = -pairwise_distances(
            query_features,
            database_features,
            metric="euclidean"
        )

    for query_index in range(len(query_features)):

        query_class = query_metadata.iloc[
            query_index
        ]["class_name"]

        relevant = (
            database_metadata["class_name"].values == query_class
        )

        total_relevant = np.sum(relevant)

        sorted_indices = np.argsort(
            score_matrix[query_index]
        )[::-1]

        for k in k_values:

            top_indices = sorted_indices[:k]
            retrieved_relevant = relevant[top_indices]

            relevant_count = np.sum(retrieved_relevant)

            cumulative_relevant = np.cumsum(
                retrieved_relevant
            )

            precision_at_positions = (
                cumulative_relevant /
                np.arange(1, k + 1)
            )

            ap = np.sum(
                precision_at_positions * retrieved_relevant
            ) / min(total_relevant, k)

            all_details.append({
                "query_index": query_index,
                "query_class": query_class,
                "method": method,
                "K": k,
                "Precision@K": relevant_count / k,
                "Recall@K": relevant_count / total_relevant,
                "AP@K": ap
            })

details_df = pd.DataFrame(all_details)

details_df.to_csv(
    details_path,
    index=False
)

# Summary results
summary_df = pd.DataFrame(results)

summary_path = os.path.join(
    output_path,
    "resnet50_finetuned_evaluation_summary.csv"
)

summary_df.to_csv(
    summary_path,
    index=False
)

print("\nFine-Tuned ResNet50 Evaluation Results:")
print(summary_df.to_string(index=False))

print("\nSaved files:")
print(details_path)
print(summary_path)

print("\nEvaluation completed successfully.")

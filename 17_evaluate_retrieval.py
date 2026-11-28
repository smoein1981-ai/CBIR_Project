
import os

import numpy as np
import pandas as pd

from sklearn.metrics.pairwise import (
    cosine_similarity,
    euclidean_distances
)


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

results_dir = os.path.join(
    project_path,
    "results",
    "tables"
)

os.makedirs(results_dir, exist_ok=True)

# K values for evaluation
k_values = [1, 5, 10]


# ---------------------------------
# 2. Load features and metadata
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

print("Data loaded successfully.")

print("Database:", database_features.shape)
print("Queries:", query_features.shape)


# ---------------------------------
# 3. Calculate similarity and distance
# ---------------------------------

print("\nCalculating Cosine Similarity...")

cosine_scores = cosine_similarity(
    query_features,
    database_features
)

print("Cosine Similarity completed.")

print("\nCalculating Euclidean Distance...")

euclidean_scores = euclidean_distances(
    query_features,
    database_features
)

print("Euclidean Distance completed.")


# ---------------------------------
# 4. Evaluation function
# ---------------------------------

def evaluate_method(scores, method_name, ascending=False):

    results = []

    total_queries = len(query_metadata)

    for query_index in range(total_queries):

        query_class = query_metadata.iloc[
            query_index
        ]["class_name"]

        # Find relevant database images
        relevant = (
            database_metadata["class_name"].values
            == query_class
        )

        total_relevant = np.sum(relevant)

        # Sort database images
        if ascending:

            ranked_indices = np.argsort(
                scores[query_index]
            )

        else:

            ranked_indices = np.argsort(
                scores[query_index]
            )[::-1]

        # Relevance of ranked images
        ranked_relevant = relevant[
            ranked_indices
        ].astype(int)

        # Calculate metrics for each K
        for k in k_values:

            top_k_relevant = ranked_relevant[:k]

            relevant_count = np.sum(
                top_k_relevant
            )

            # Precision@K
            precision = relevant_count / k

            # Recall@K
            recall = relevant_count / total_relevant

            # Average Precision@K
            cumulative_relevant = np.cumsum(
                top_k_relevant
            )

            positions = np.arange(1, k + 1)

            precision_at_positions = (
                cumulative_relevant / positions
            )

            average_precision = np.sum(
                precision_at_positions * top_k_relevant
            ) / min(total_relevant, k)

            results.append({
                "method": method_name,
                "query_index": query_index,
                "query_class": query_class,
                "K": k,
                "precision": precision,
                "recall": recall,
                "AP": average_precision
            })

        # Progress information
        if (query_index + 1) % 100 == 0:

            print(
                f"{method_name}: "
                f"{query_index + 1}/{total_queries} queries evaluated"
            )

    return pd.DataFrame(results)


# ---------------------------------
# 5. Evaluate Cosine Similarity
# ---------------------------------

print("\nEvaluating Cosine Similarity...")

cosine_results = evaluate_method(
    cosine_scores,
    "Cosine Similarity",
    ascending=False
)


# ---------------------------------
# 6. Evaluate Euclidean Distance
# ---------------------------------

print("\nEvaluating Euclidean Distance...")

euclidean_results = evaluate_method(
    euclidean_scores,
    "Euclidean Distance",
    ascending=True
)


# ---------------------------------
# 7. Combine results
# ---------------------------------

all_results = pd.concat(
    [cosine_results, euclidean_results],
    ignore_index=True
)


# ---------------------------------
# 8. Calculate average metrics
# ---------------------------------

summary = all_results.groupby(
    ["method", "K"]
)[
    ["precision", "recall", "AP"]
].mean().reset_index()

summary = summary.rename(
    columns={
        "precision": "Precision@K",
        "recall": "Recall@K",
        "AP": "mAP@K"
    }
)


# ---------------------------------
# 9. Save evaluation results
# ---------------------------------

details_path = os.path.join(
    results_dir,
    "custom_cnn_no_bn_evaluation_details.csv"
)

summary_path = os.path.join(
    results_dir,
    "custom_cnn_no_bn_evaluation_summary.csv"
)

all_results.to_csv(
    details_path,
    index=False
)

summary.to_csv(
    summary_path,
    index=False
)


# ---------------------------------
# 10. Display final results
# ---------------------------------

print("\nEvaluation Summary")
print("------------------")

print(
    summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nSaved files:")
print(details_path)
print(summary_path)

print("\nRetrieval evaluation completed successfully.")

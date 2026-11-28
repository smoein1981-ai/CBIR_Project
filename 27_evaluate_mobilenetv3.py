
import os
import numpy as np
import pandas as pd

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

print("Data loaded successfully.")
print("Database:", database_features.shape)
print("Queries:", query_features.shape)


# Evaluation settings
k_values = [1, 5, 10]

results = []


# Calculate similarities
print("\nCalculating Cosine Similarity...")

cosine_scores = cosine_similarity(
    query_features,
    database_features
)

print("Cosine Similarity completed.")


# Calculate distances
print("\nCalculating Euclidean Distance...")

euclidean_scores = pairwise_distances(
    query_features,
    database_features,
    metric="euclidean"
)

print("Euclidean Distance completed.")


# Evaluation function
def evaluate_method(scores, method_name, higher_is_better):

    for query_index in range(len(query_features)):

        query_class = query_metadata.iloc[
            query_index
        ]["class_name"]

        relevant = (
            database_metadata["class_name"].values
            == query_class
        )

        total_relevant = np.sum(relevant)

        if higher_is_better:

            ranked_indices = np.argsort(
                scores[query_index]
            )[::-1]

        else:

            ranked_indices = np.argsort(
                scores[query_index]
            )

        for k in k_values:

            top_k = ranked_indices[:k]

            retrieved_relevant = relevant[top_k]

            precision = (
                np.sum(retrieved_relevant) / k
            )

            recall = (
                np.sum(retrieved_relevant) / total_relevant
                if total_relevant > 0 else 0
            )

            # Calculate Average Precision at K
            relevant_positions = np.where(
                retrieved_relevant
            )[0]

            precision_values = []

            for position in relevant_positions:

                precision_at_position = (
                    np.sum(retrieved_relevant[:position + 1])
                    / (position + 1)
                )

                precision_values.append(
                    precision_at_position
                )

            if len(precision_values) > 0:

                average_precision = (
                    np.sum(precision_values)
                    / min(total_relevant, k)
                )

            else:

                average_precision = 0

            results.append({
                "method": method_name,
                "query_index": query_index,
                "query_class": query_class,
                "K": k,
                "Precision@K": precision,
                "Recall@K": recall,
                "AP@K": average_precision
            })


# Evaluate Cosine Similarity
print("\nEvaluating Cosine Similarity...")

evaluate_method(
    cosine_scores,
    "Cosine Similarity",
    True
)

print("Cosine Similarity evaluation completed.")


# Evaluate Euclidean Distance
print("\nEvaluating Euclidean Distance...")

evaluate_method(
    euclidean_scores,
    "Euclidean Distance",
    False
)

print("Euclidean Distance evaluation completed.")


# Save detailed results
details_df = pd.DataFrame(results)

details_path = os.path.join(
    project_path,
    "results",
    "tables",
    "mobilenetv3_evaluation_details.csv"
)

details_df.to_csv(
    details_path,
    index=False
)


# Calculate mean metrics
summary_df = (
    details_df
    .groupby(["method", "K"])[
        ["Precision@K", "Recall@K", "AP@K"]
    ]
    .mean()
    .reset_index()
)

summary_df = summary_df.rename(
    columns={"AP@K": "mAP@K"}
)


# Save summary
summary_path = os.path.join(
    project_path,
    "results",
    "tables",
    "mobilenetv3_evaluation_summary.csv"
)

summary_df.to_csv(
    summary_path,
    index=False
)


# Display results
print("\nMobileNetV3 Evaluation Results:")

print(
    summary_df.to_string(index=False)
)

print("\nEvaluation completed successfully.")

print("\nSaved files:")
print(details_path)
print(summary_path)

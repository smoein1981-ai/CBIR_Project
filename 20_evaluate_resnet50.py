
import os
import numpy as np
import pandas as pd

from sklearn.metrics.pairwise import (
    cosine_similarity,
    euclidean_distances
)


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

output_path = os.path.join(
    project_path,
    "results",
    "tables"
)

os.makedirs(output_path, exist_ok=True)

k_values = [1, 5, 10]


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
# 4. Calculate similarity and distance
# ---------------------------------------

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


# ---------------------------------------
# 5. Evaluation function
# ---------------------------------------

def evaluate_method(
    scores,
    method_name,
    ascending=False
):

    results = []

    number_of_queries = len(query_metadata)

    for query_index in range(number_of_queries):

        query_class = query_metadata.loc[
            query_index,
            "class_name"
        ]

        # Find relevant database images
        relevant = (
            database_metadata["class_name"].values
            == query_class
        )

        total_relevant = np.sum(relevant)

        # Sort retrieved images
        if ascending:

            ranked_indices = np.argsort(
                scores[query_index]
            )

        else:

            ranked_indices = np.argsort(
                scores[query_index]
            )[::-1]

        ranked_relevant = relevant[
            ranked_indices
        ]

        # Evaluate different K values
        for k in k_values:

            top_k_relevant = ranked_relevant[:k]

            relevant_count = np.sum(
                top_k_relevant
            )

            precision = (
                relevant_count / k
            )

            recall = (
                relevant_count / total_relevant
            )

            # Calculate Average Precision at K
            precision_at_positions = []

            for position in range(k):

                if ranked_relevant[position]:

                    precision_at_position = (
                        np.sum(
                            ranked_relevant[:position + 1]
                        )
                        / (position + 1)
                    )

                    precision_at_positions.append(
                        precision_at_position
                    )

            if len(precision_at_positions) > 0:

                average_precision = (
                    np.sum(precision_at_positions)
                    / min(total_relevant, k)
                )

            else:

                average_precision = 0

            results.append({

                "method": method_name,

                "query_index": query_index,

                "query_class": query_class,

                "K": k,

                "precision": precision,

                "recall": recall,

                "AP": average_precision

            })

        # Show progress
        if (query_index + 1) % 100 == 0:

            print(
                f"{method_name}: "
                f"{query_index + 1}/{number_of_queries} "
                "queries evaluated"
            )

    return pd.DataFrame(results)


# ---------------------------------------
# 6. Evaluate Cosine Similarity
# ---------------------------------------

print("\nEvaluating Cosine Similarity...")

cosine_results = evaluate_method(
    cosine_scores,
    "Cosine Similarity",
    ascending=False
)


# ---------------------------------------
# 7. Evaluate Euclidean Distance
# ---------------------------------------

print("\nEvaluating Euclidean Distance...")

euclidean_results = evaluate_method(
    euclidean_scores,
    "Euclidean Distance",
    ascending=True
)


# ---------------------------------------
# 8. Combine evaluation results
# ---------------------------------------

all_results = pd.concat(
    [
        cosine_results,
        euclidean_results
    ],
    ignore_index=True
)


# ---------------------------------------
# 9. Calculate final metrics
# ---------------------------------------

summary = all_results.groupby(
    ["method", "K"]
).agg({

    "precision": "mean",

    "recall": "mean",

    "AP": "mean"

}).reset_index()


summary = summary.rename(columns={

    "precision": "Precision@K",

    "recall": "Recall@K",

    "AP": "mAP@K"

})


# ---------------------------------------
# 10. Save evaluation results
# ---------------------------------------

details_file = os.path.join(
    output_path,
    "resnet50_evaluation_details.csv"
)

summary_file = os.path.join(
    output_path,
    "resnet50_evaluation_summary.csv"
)

all_results.to_csv(
    details_file,
    index=False
)

summary.to_csv(
    summary_file,
    index=False
)


# ---------------------------------------
# 11. Display final results
# ---------------------------------------

print("\nEvaluation Summary")
print("------------------")

print(
    summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nSaved files:")

print(details_file)

print(summary_file)

print("\nResNet50 retrieval evaluation completed successfully.")

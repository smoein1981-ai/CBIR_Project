
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

project_path = r"D:\CBIR_Project"

embedding_path = os.path.join(
    project_path,
    "results",
    "embeddings",
    "arcface"
)

embedding_file = os.path.join(
    embedding_path,
    "lfw_arcface_embeddings_subset.npy"
)

metadata_file = os.path.join(
    embedding_path,
    "lfw_arcface_metadata_subset.csv"
)

pairs_file = os.path.join(
    embedding_path,
    "lfw_arcface_verification_pairs.csv"
)

results_path = os.path.join(
    project_path,
    "results",
    "tables"
)

figures_path = os.path.join(
    project_path,
    "results",
    "figures"
)

os.makedirs(results_path, exist_ok=True)
os.makedirs(figures_path, exist_ok=True)


# --------------------------------------------------
# 2. Load embeddings and metadata
# --------------------------------------------------

print("Loading ArcFace embeddings...")

embeddings = np.load(embedding_file)

metadata = pd.read_csv(metadata_file)

pairs_df = pd.read_csv(pairs_file)

print("Embeddings shape:", embeddings.shape)
print("Metadata shape:", metadata.shape)


# --------------------------------------------------
# 3. Normalize embeddings
# --------------------------------------------------

norms = np.linalg.norm(
    embeddings,
    axis=1,
    keepdims=True
)

embeddings = embeddings / np.maximum(
    norms,
    1e-12
)


# --------------------------------------------------
# 4. Select test identities
# --------------------------------------------------

test_people = sorted(
    pairs_df.loc[
        pairs_df["split"] == "test",
        "person1"
    ].unique()
)

print("\nTest identities:", len(test_people))


# --------------------------------------------------
# 5. Create Gallery and Query sets
# --------------------------------------------------

rng = np.random.default_rng(42)

gallery_indices = []
query_indices = []

for person in test_people:

    person_indices = metadata.index[
        metadata["person_name"] == person
    ].to_numpy()

    if len(person_indices) != 5:
        raise ValueError(
            f"Expected 5 images for {person}"
        )

    shuffled_indices = rng.permutation(
        person_indices
    )

    gallery_indices.append(
        int(shuffled_indices[0])
    )

    query_indices.extend(
        shuffled_indices[1:].tolist()
    )


gallery_embeddings = embeddings[
    gallery_indices
]

gallery_labels = metadata.iloc[
    gallery_indices
]["person_name"].to_numpy()


# --------------------------------------------------
# 6. Calculate ranked identification results
# --------------------------------------------------

print("\nCalculating ranked results...")

ranked_results = []

for query_index in query_indices:

    query_embedding = embeddings[
        query_index
    ]

    actual_person = metadata.loc[
        query_index,
        "person_name"
    ]

    similarities = np.dot(
        gallery_embeddings,
        query_embedding
    )

    ranked_indices = np.argsort(
        similarities
    )[::-1]

    ranked_people = gallery_labels[
        ranked_indices
    ]

    # Find the position of the correct identity
    correct_positions = np.where(
        ranked_people == actual_person
    )[0]

    if len(correct_positions) == 0:
        correct_rank = len(gallery_labels) + 1
    else:
        correct_rank = int(
            correct_positions[0] + 1
        )

    ranked_results.append({
        "query_index": int(query_index),
        "actual_person": actual_person,
        "correct_rank": correct_rank
    })


ranked_df = pd.DataFrame(ranked_results)


# --------------------------------------------------
# 7. Calculate CMC and Rank-K
# --------------------------------------------------

total_queries = len(ranked_df)

max_rank = len(gallery_indices)

cmc_values = []

for rank in range(1, max_rank + 1):

    correct_count = (
        ranked_df["correct_rank"] <= rank
    ).sum()

    accuracy = correct_count / total_queries

    cmc_values.append(accuracy)


# Selected Rank-K values
selected_ranks = [1, 5, 10, 20, 50]

summary_rows = []

for rank in selected_ranks:

    accuracy = cmc_values[rank - 1]

    summary_rows.append({
        "Rank": rank,
        "Identification_Accuracy": accuracy
    })


summary_df = pd.DataFrame(summary_rows)


# --------------------------------------------------
# 8. Display results
# --------------------------------------------------

print("\nArcFace CMC Evaluation Results")
print("--------------------------------")

print("Gallery identities:", len(gallery_indices))

print("Query images:", total_queries)

print("\nRank-K Accuracy:")

print(
    summary_df.to_string(index=False)
)

print("\nCMC values calculated successfully.")


# --------------------------------------------------
# 9. Save CMC results
# --------------------------------------------------

cmc_df = pd.DataFrame({
    "Rank": range(1, max_rank + 1),
    "CMC_Accuracy": cmc_values
})

cmc_file = os.path.join(
    results_path,
    "arcface_cmc_curve.csv"
)

cmc_df.to_csv(
    cmc_file,
    index=False
)


# Save Rank-K summary
summary_file = os.path.join(
    results_path,
    "arcface_rank_k_summary.csv"
)

summary_df.to_csv(
    summary_file,
    index=False
)


# Save individual query ranks
ranked_file = os.path.join(
    results_path,
    "arcface_query_ranks.csv"
)

ranked_df.to_csv(
    ranked_file,
    index=False
)


# --------------------------------------------------
# 10. Plot CMC curve
# --------------------------------------------------

plt.figure(figsize=(9, 6))

plt.plot(
    cmc_df["Rank"],
    cmc_df["CMC_Accuracy"],
    linewidth=2,
    label="ArcFace"
)

plt.scatter(
    selected_ranks,
    summary_df["Identification_Accuracy"],
    label="Rank-K",
    zorder=3
)

plt.xlabel("Rank")

plt.ylabel("Identification Accuracy")

plt.title("ArcFace Cumulative Matching Characteristic")

plt.xlim(1, max_rank)

plt.ylim(0, 1.05)

plt.grid(alpha=0.3)

plt.legend()

plt.tight_layout()

figure_file = os.path.join(
    figures_path,
    "arcface_cmc_curve.png"
)

plt.savefig(
    figure_file,
    dpi=300
)

plt.close()


# --------------------------------------------------
# 11. Final message
# --------------------------------------------------

print("\nSaved files:")

print(cmc_file)

print(summary_file)

print(ranked_file)

print(figure_file)

print("\nArcFace CMC evaluation completed.")

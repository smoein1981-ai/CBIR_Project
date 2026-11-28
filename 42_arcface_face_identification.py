
import os
import numpy as np
import pandas as pd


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

output_path = os.path.join(
    project_path,
    "results",
    "tables"
)

os.makedirs(output_path, exist_ok=True)


# --------------------------------------------------
# 2. Load embeddings and metadata
# --------------------------------------------------

print("Loading ArcFace embeddings...")

embeddings = np.load(embedding_file)

metadata = pd.read_csv(metadata_file)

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

embeddings = embeddings / np.maximum(norms, 1e-12)


# --------------------------------------------------
# 4. Load test identities
# --------------------------------------------------

pairs_file = os.path.join(
    embedding_path,
    "lfw_arcface_verification_pairs.csv"
)

pairs_df = pd.read_csv(pairs_file)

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

    # One image for Gallery
    gallery_indices.append(
        int(shuffled_indices[0])
    )

    # Four images for Query
    query_indices.extend(
        shuffled_indices[1:].tolist()
    )


print("Gallery images:", len(gallery_indices))
print("Query images:", len(query_indices))


# --------------------------------------------------
# 6. Extract Gallery embeddings
# --------------------------------------------------

gallery_embeddings = embeddings[
    gallery_indices
]

gallery_labels = metadata.iloc[
    gallery_indices
]["person_name"].to_numpy()


# --------------------------------------------------
# 7. Perform Face Identification
# --------------------------------------------------

print("\nPerforming ArcFace identification...")

results = []

for query_index in query_indices:

    query_embedding = embeddings[
        query_index
    ]

    query_person = metadata.loc[
        query_index,
        "person_name"
    ]

    # Cosine similarity
    similarities = np.dot(
        gallery_embeddings,
        query_embedding
    )

    # Sort from highest to lowest similarity
    ranked_indices = np.argsort(
        similarities
    )[::-1]

    predicted_person = gallery_labels[
        ranked_indices[0]
    ]

    best_similarity = similarities[
        ranked_indices[0]
    ]

    # Check whether the correct identity is in top 1
    correct = (
        predicted_person == query_person
    )

    results.append({
        "query_index": int(query_index),
        "actual_person": query_person,
        "predicted_person": predicted_person,
        "similarity": float(best_similarity),
        "correct": int(correct)
    })


# --------------------------------------------------
# 8. Calculate identification accuracy
# --------------------------------------------------

results_df = pd.DataFrame(results)

correct_count = int(
    results_df["correct"].sum()
)

total_queries = len(results_df)

identification_accuracy = (
    correct_count / total_queries
)

print("\nArcFace Face Identification Results")
print("-----------------------------------")

print("Total Gallery identities:", len(gallery_indices))

print("Total Query images:", total_queries)

print("Correct identifications:", correct_count)

print(
    "Incorrect identifications:",
    total_queries - correct_count
)

print(
    f"Rank-1 Identification Accuracy: "
    f"{identification_accuracy:.4f}"
)


# --------------------------------------------------
# 9. Save results
# --------------------------------------------------

results_file = os.path.join(
    output_path,
    "arcface_face_identification_results.csv"
)

results_df.to_csv(
    results_file,
    index=False
)


summary_df = pd.DataFrame([{
    "model": "ArcFace",
    "gallery_identities": len(gallery_indices),
    "gallery_images": len(gallery_indices),
    "query_images": total_queries,
    "correct_identifications": correct_count,
    "incorrect_identifications": total_queries - correct_count,
    "rank1_accuracy": identification_accuracy
}])

summary_file = os.path.join(
    output_path,
    "arcface_face_identification_summary.csv"
)

summary_df.to_csv(
    summary_file,
    index=False
)


# --------------------------------------------------
# 10. Display sample predictions
# --------------------------------------------------

print("\nSample predictions:")

print(
    results_df.head(10).to_string(
        index=False
    )
)


print("\nSaved files:")

print(results_file)

print(summary_file)

print("\nArcFace face identification completed.")

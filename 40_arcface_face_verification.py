
import os
import numpy as np
import pandas as pd

from itertools import combinations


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

output_file = os.path.join(
    embedding_path,
    "lfw_arcface_verification_pairs.csv"
)

summary_file = os.path.join(
    embedding_path,
    "lfw_arcface_verification_summary.csv"
)


# --------------------------------------------------
# 2. Settings
# --------------------------------------------------

RANDOM_STATE = 42
VALIDATION_PEOPLE = 50
TEST_PEOPLE = 50


# --------------------------------------------------
# 3. Load embeddings and metadata
# --------------------------------------------------

print("Loading ArcFace embeddings...")

embeddings = np.load(embedding_file)

metadata = pd.read_csv(metadata_file)

print("Embeddings shape:", embeddings.shape)
print("Metadata shape:", metadata.shape)

if len(embeddings) != len(metadata):
    raise ValueError(
        "Number of embeddings and metadata rows do not match."
    )

# Normalize embeddings for cosine similarity
norms = np.linalg.norm(
    embeddings,
    axis=1,
    keepdims=True
)

embeddings = embeddings / np.maximum(norms, 1e-12)


# --------------------------------------------------
# 4. Prepare identity groups
# --------------------------------------------------

person_names = sorted(
    metadata["person_name"].unique()
)

print("\nTotal identities:", len(person_names))

if len(person_names) != 100:
    raise ValueError(
        "Expected exactly 100 identities."
    )

person_to_indices = {}

for person in person_names:

    indices = metadata.index[
        metadata["person_name"] == person
    ].to_numpy()

    if len(indices) != 5:
        raise ValueError(
            f"{person} does not have exactly 5 images."
        )

    person_to_indices[person] = indices


# --------------------------------------------------
# 5. Split identities into validation and test
# --------------------------------------------------

rng = np.random.default_rng(RANDOM_STATE)

shuffled_people = rng.permutation(person_names)

validation_people = sorted(
    shuffled_people[:VALIDATION_PEOPLE].tolist()
)

test_people = sorted(
    shuffled_people[VALIDATION_PEOPLE:].tolist()
)

print("\nIdentity split:")
print("Validation people:", len(validation_people))
print("Test people:", len(test_people))


# --------------------------------------------------
# 6. Create verification pairs
# --------------------------------------------------

all_pairs = []


def create_pairs(selected_people, split_name):

    positive_pairs = []
    negative_pairs = []

    # ----------------------------------------------
    # Positive pairs: same identity
    # ----------------------------------------------

    for person in selected_people:

        indices = person_to_indices[person]

        for index1, index2 in combinations(indices, 2):

            positive_pairs.append({
                "split": split_name,
                "image1_index": int(index1),
                "image2_index": int(index2),
                "person1": person,
                "person2": person,
                "label": 1
            })

    # ----------------------------------------------
    # Negative pairs: different identities
    # ----------------------------------------------

    possible_person_pairs = list(
        combinations(selected_people, 2)
    )

    selected_negative_pairs = rng.choice(
        len(possible_person_pairs),
        size=len(positive_pairs),
        replace=False
    )

    for pair_index in selected_negative_pairs:

        person1, person2 = possible_person_pairs[pair_index]

        index1 = int(
            rng.choice(person_to_indices[person1])
        )

        index2 = int(
            rng.choice(person_to_indices[person2])
        )

        negative_pairs.append({
            "split": split_name,
            "image1_index": index1,
            "image2_index": index2,
            "person1": person1,
            "person2": person2,
            "label": 0
        })

    return positive_pairs + negative_pairs


# Create validation pairs
validation_pairs = create_pairs(
    validation_people,
    "validation"
)

# Create test pairs
test_pairs = create_pairs(
    test_people,
    "test"
)

all_pairs = validation_pairs + test_pairs

pairs_df = pd.DataFrame(all_pairs)


# --------------------------------------------------
# 7. Calculate cosine similarity
# --------------------------------------------------

print("\nCalculating cosine similarity...")

similarity_scores = []

for _, row in pairs_df.iterrows():

    index1 = int(row["image1_index"])
    index2 = int(row["image2_index"])

    vector1 = embeddings[index1]
    vector2 = embeddings[index2]

    similarity = np.dot(
        vector1,
        vector2
    )

    similarity_scores.append(float(similarity))


pairs_df["cosine_similarity"] = similarity_scores


# --------------------------------------------------
# 8. Save verification pairs
# --------------------------------------------------

pairs_df.to_csv(
    output_file,
    index=False
)


# --------------------------------------------------
# 9. Create summary
# --------------------------------------------------

summary_rows = []

for split_name in ["validation", "test"]:

    split_df = pairs_df[
        pairs_df["split"] == split_name
    ]

    positive_count = int(
        (split_df["label"] == 1).sum()
    )

    negative_count = int(
        (split_df["label"] == 0).sum()
    )

    summary_rows.append({
        "split": split_name,
        "total_pairs": len(split_df),
        "positive_pairs": positive_count,
        "negative_pairs": negative_count,
        "positive_mean_similarity": split_df.loc[
            split_df["label"] == 1,
            "cosine_similarity"
        ].mean(),
        "negative_mean_similarity": split_df.loc[
            split_df["label"] == 0,
            "cosine_similarity"
        ].mean()
    })


summary_df = pd.DataFrame(summary_rows)

summary_df.to_csv(
    summary_file,
    index=False
)


# --------------------------------------------------
# 10. Display results
# --------------------------------------------------

print("\nArcFace Face Verification Results")

print("----------------------------------")

print("Total pairs:", len(pairs_df))

print("\nValidation pairs:")
print(
    pairs_df[
        pairs_df["split"] == "validation"
    ]["label"].value_counts().sort_index()
)

print("\nTest pairs:")
print(
    pairs_df[
        pairs_df["split"] == "test"
    ]["label"].value_counts().sort_index()
)

print("\nSimilarity summary:")
print(summary_df.to_string(index=False))

print("\nSaved files:")
print(output_file)
print(summary_file)

print("\nFace verification pair preparation completed.")

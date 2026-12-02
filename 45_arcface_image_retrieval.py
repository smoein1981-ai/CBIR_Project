
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image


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

figures_path = os.path.join(
    project_path,
    "results",
    "figures"
)

tables_path = os.path.join(
    project_path,
    "results",
    "tables"
)

os.makedirs(figures_path, exist_ok=True)
os.makedirs(tables_path, exist_ok=True)


# --------------------------------------------------
# 2. Load embeddings and metadata
# --------------------------------------------------

print("Loading ArcFace embeddings...")

embeddings = np.load(embedding_file)

metadata = pd.read_csv(metadata_file)

pairs_df = pd.read_csv(pairs_file)

print("Embedding shape:", embeddings.shape)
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
# 4. Create Gallery and Query sets
# --------------------------------------------------

rng = np.random.default_rng(42)

test_people = sorted(
    pairs_df.loc[
        pairs_df["split"] == "test",
        "person1"
    ].unique()
)

gallery_indices = []
query_indices = []

for person in test_people:

    person_indices = metadata.index[
        metadata["person_name"] == person
    ].to_numpy()

    if len(person_indices) != 5:
        raise ValueError(
            f"Expected 5 images for {person}, "
            f"but found {len(person_indices)}"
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


gallery_embeddings = embeddings[
    gallery_indices
]

print("\nGallery images:", len(gallery_indices))
print("Query images:", len(query_indices))


# --------------------------------------------------
# 5. Select one Query image
# --------------------------------------------------

# Select the first Query image
query_index = query_indices[0]

query_embedding = embeddings[
    query_index
]

query_person = metadata.loc[
    query_index,
    "person_name"
]

query_image_path = metadata.loc[
    query_index,
    "image_path"
]

print("\nSelected Query image:")
print(query_image_path)

print("Actual identity:", query_person)


# --------------------------------------------------
# 6. Calculate Cosine Similarity
# --------------------------------------------------

similarities = np.dot(
    gallery_embeddings,
    query_embedding
)

ranked_positions = np.argsort(
    similarities
)[::-1]

top_k = 10

top_positions = ranked_positions[:top_k]

top_gallery_indices = [
    gallery_indices[position]
    for position in top_positions
]

top_scores = similarities[
    top_positions
]


# --------------------------------------------------
# 7. Prepare Top-10 results
# --------------------------------------------------

results = []

for rank, (index, score) in enumerate(
    zip(top_gallery_indices, top_scores),
    start=1
):

    results.append({

        "rank": rank,

        "query_person": query_person,

        "retrieved_person": metadata.loc[
            index,
            "person_name"
        ],

        "similarity": float(score),

        "image_path": metadata.loc[
            index,
            "image_path"
        ]

    })


results_df = pd.DataFrame(results)

print("\nArcFace Top-10 Retrieval Results")

print(
    results_df.to_string(index=False)
)


# --------------------------------------------------
# 8. Save CSV results
# --------------------------------------------------

csv_file = os.path.join(
    tables_path,
    "arcface_top10_retrieval.csv"
)

results_df.to_csv(
    csv_file,
    index=False
)


# --------------------------------------------------
# 9. Visualize Query and Retrieved Images
# --------------------------------------------------

fig, axes = plt.subplots(
    3,
    4,
    figsize=(16, 12)
)

axes = axes.flatten()


# Display Query image
query_image = Image.open(
    query_image_path
).convert("RGB")

axes[0].imshow(query_image)

axes[0].set_title(
    f"QUERY\n{query_person}",
    fontsize=11,
    fontweight="bold"
)

axes[0].axis("off")


# Display Top-10 retrieved images
for rank, (index, score) in enumerate(
    zip(top_gallery_indices, top_scores),
    start=1
):

    image_path = metadata.loc[
        index,
        "image_path"
    ]

    person = metadata.loc[
        index,
        "person_name"
    ]

    image = Image.open(
        image_path
    ).convert("RGB")

    axes[rank].imshow(image)

    axes[rank].set_title(
        f"Rank {rank}\n"
        f"{person}\n"
        f"Cosine: {score:.4f}",
        fontsize=9
    )

    axes[rank].axis("off")


# Hide unused axes
for i in range(11, len(axes)):

    axes[i].axis("off")


plt.suptitle(
    "ArcFace Top-10 Face Image Retrieval",
    fontsize=16,
    fontweight="bold"
)

plt.tight_layout()


# --------------------------------------------------
# 10. Save visualization
# --------------------------------------------------

figure_file = os.path.join(
    figures_path,
    "arcface_top10_retrieval.png"
)

plt.savefig(
    figure_file,
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# --------------------------------------------------
# 11. Final report
# --------------------------------------------------

print("\nRetrieval completed successfully.")

print("Query identity:", query_person)

print("Gallery size:", len(gallery_indices))

print("Retrieved images:", len(results_df))

print("\nSaved files:")

print(csv_file)

print(figure_file)

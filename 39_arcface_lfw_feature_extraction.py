
import os
import cv2
import numpy as np
import pandas as pd

from tqdm import tqdm
from insightface.app import FaceAnalysis


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

project_path = r"D:\CBIR_Project"

metadata_path = os.path.join(
    project_path,
    "results",
    "tables",
    "lfw_metadata.csv"
)

model_root = os.path.join(
    project_path,
    "models",
    "insightface"
)

output_path = os.path.join(
    project_path,
    "results",
    "embeddings",
    "arcface"
)

os.makedirs(output_path, exist_ok=True)


# --------------------------------------------------
# 2. Subset settings
# --------------------------------------------------

MIN_IMAGES_PER_PERSON = 5
MAX_PEOPLE = 100
IMAGES_PER_PERSON = 5
RANDOM_STATE = 42


# --------------------------------------------------
# 3. Load LFW metadata
# --------------------------------------------------

print("Loading LFW metadata...")

df = pd.read_csv(metadata_path)

print("Total LFW images:", len(df))

print("Total people:", df["person_name"].nunique())


# --------------------------------------------------
# 4. Select people with enough images
# --------------------------------------------------

person_counts = df["person_name"].value_counts()

eligible_people = person_counts[
    person_counts >= MIN_IMAGES_PER_PERSON
].index.tolist()

print("\nPeople with at least 5 images:", len(eligible_people))

if len(eligible_people) < MAX_PEOPLE:
    raise ValueError(
        "There are not enough eligible people for the selected subset."
    )


# --------------------------------------------------
# 5. Randomly select 100 people
# --------------------------------------------------

rng = np.random.default_rng(RANDOM_STATE)

selected_people = rng.choice(
    eligible_people,
    size=MAX_PEOPLE,
    replace=False
)

selected_people = sorted(selected_people.tolist())


# --------------------------------------------------
# 6. Select 5 images from each person
# --------------------------------------------------

subset_list = []

for person in selected_people:

    person_images = df[
        df["person_name"] == person
    ]

    selected_images = person_images.sample(
        n=IMAGES_PER_PERSON,
        random_state=RANDOM_STATE
    )

    subset_list.append(selected_images)


subset_df = pd.concat(
    subset_list,
    ignore_index=True
)

print("\nSubset information:")
print("Selected people:", subset_df["person_name"].nunique())
print("Selected images:", len(subset_df))


# Save selected image list
subset_file = os.path.join(
    output_path,
    "lfw_arcface_selected_subset.csv"
)

subset_df.to_csv(
    subset_file,
    index=False
)


# --------------------------------------------------
# 7. Load pretrained ArcFace model
# --------------------------------------------------

print("\nLoading ArcFace model...")

app = FaceAnalysis(
    name="buffalo_l",
    root=model_root,
    providers=["CPUExecutionProvider"]
)

app.prepare(
    ctx_id=0,
    det_size=(640, 640)
)

print("ArcFace model loaded successfully.")


# --------------------------------------------------
# 8. Extract face embeddings
# --------------------------------------------------

embeddings = []
metadata = []
failed_images = []

successful_images = 0
failed_count = 0

print("\nExtracting ArcFace features...")

for index, row in tqdm(
    subset_df.iterrows(),
    total=len(subset_df)
):

    image_path = row["image_path"]
    person_name = row["person_name"]

    try:

        # Check image path
        if not os.path.exists(image_path):

            failed_count += 1

            failed_images.append({
                "image_path": image_path,
                "person_name": person_name,
                "reason": "File not found"
            })

            continue

        # Read image
        image = cv2.imread(image_path)

        if image is None:

            failed_count += 1

            failed_images.append({
                "image_path": image_path,
                "person_name": person_name,
                "reason": "Cannot read image"
            })

            continue

        # Detect faces
        faces = app.get(image)

        if len(faces) == 0:

            failed_count += 1

            failed_images.append({
                "image_path": image_path,
                "person_name": person_name,
                "reason": "No face detected"
            })

            continue

        # Select face with highest detection score
        best_face = max(
            faces,
            key=lambda face: face.det_score
        )

        # Extract normalized embedding
        embedding = best_face.normed_embedding

        embeddings.append(embedding)

        metadata.append({
            "image_path": image_path,
            "person_name": person_name,
            "det_score": float(best_face.det_score)
        })

        successful_images += 1

    except Exception as error:

        failed_count += 1

        failed_images.append({
            "image_path": image_path,
            "person_name": person_name,
            "reason": str(error)
        })


# --------------------------------------------------
# 9. Convert results to arrays and DataFrames
# --------------------------------------------------

if len(embeddings) == 0:
    raise RuntimeError("No face embeddings were extracted.")

embeddings = np.array(
    embeddings,
    dtype=np.float32
)

metadata_df = pd.DataFrame(metadata)

failed_df = pd.DataFrame(failed_images)


# --------------------------------------------------
# 10. Save extracted features
# --------------------------------------------------

embedding_file = os.path.join(
    output_path,
    "lfw_arcface_embeddings_subset.npy"
)

metadata_file = os.path.join(
    output_path,
    "lfw_arcface_metadata_subset.csv"
)

failed_file = os.path.join(
    output_path,
    "lfw_arcface_failed_images.csv"
)

np.save(
    embedding_file,
    embeddings
)

metadata_df.to_csv(
    metadata_file,
    index=False
)

failed_df.to_csv(
    failed_file,
    index=False
)


# --------------------------------------------------
# 11. Display final results
# --------------------------------------------------

print("\nArcFace Feature Extraction Results")

print("----------------------------------")

print("Original LFW images:", len(df))

print("Selected people:", len(selected_people))

print("Selected images:", len(subset_df))

print("Successfully processed:", successful_images)

print("Failed images:", failed_count)

print("Embedding shape:", embeddings.shape)

print("Feature dimension:", embeddings.shape[1])

print(
    "Successfully represented people:",
    metadata_df["person_name"].nunique()
)

print("\nSaved files:")

print(embedding_file)
print(metadata_file)
print(subset_file)
print(failed_file)

print("\nArcFace subset extraction completed.")


import os
import random
import pandas as pd

# Project path
project_path = r"D:\CBIR_Project"

# Input file
metadata_file = os.path.join(
    project_path,
    "results",
    "tables",
    "lfw_metadata.csv"
)

# Output file
output_file = os.path.join(
    project_path,
    "results",
    "tables",
    "lfw_face_pairs.csv"
)

# Random seed
random.seed(42)

# Number of pairs
positive_pairs_count = 2000
negative_pairs_count = 2000

# Load metadata
df = pd.read_csv(metadata_file)

# Group images by person
person_groups = {}

for person_name, group in df.groupby("person_name"):

    image_paths = group["image_path"].tolist()

    if len(image_paths) >= 2:
        person_groups[person_name] = image_paths

# Eligible people
eligible_people = list(person_groups.keys())

print("LFW Face Pair Preparation")
print("--------------------------")
print("Total people:", df["person_name"].nunique())
print("Eligible people:", len(eligible_people))

# Prepare positive pairs
positive_pairs = []

for person_name, image_paths in person_groups.items():

    # Generate all possible combinations
    possible_pairs = []

    for i in range(len(image_paths)):
        for j in range(i + 1, len(image_paths)):

            possible_pairs.append((
                image_paths[i],
                image_paths[j]
            ))

    for image1, image2 in possible_pairs:

        positive_pairs.append({
            "image1": image1,
            "image2": image2,
            "person1": person_name,
            "person2": person_name,
            "label": 1
        })

# Select positive pairs
if len(positive_pairs) < positive_pairs_count:
    raise ValueError(
        "Not enough positive pairs."
    )

positive_pairs = random.sample(
    positive_pairs,
    positive_pairs_count
)

# Prepare negative pairs
negative_pairs = []
used_negative_pairs = set()

while len(negative_pairs) < negative_pairs_count:

    person1, person2 = random.sample(
        eligible_people,
        2
    )

    image1 = random.choice(person_groups[person1])
    image2 = random.choice(person_groups[person2])

    # Avoid duplicate pairs
    pair_key = tuple(sorted((image1, image2)))

    if pair_key in used_negative_pairs:
        continue

    used_negative_pairs.add(pair_key)

    negative_pairs.append({
        "image1": image1,
        "image2": image2,
        "person1": person1,
        "person2": person2,
        "label": 0
    })

# Combine pairs
all_pairs = positive_pairs + negative_pairs

# Shuffle pairs
random.shuffle(all_pairs)

# Create DataFrame
pairs_df = pd.DataFrame(all_pairs)

# Save CSV
pairs_df.to_csv(
    output_file,
    index=False
)

# Display statistics
print("\nPair Dataset Information")
print("-------------------------")

print("Total pairs:", len(pairs_df))
print(
    "Positive pairs:",
    (pairs_df["label"] == 1).sum()
)
print(
    "Negative pairs:",
    (pairs_df["label"] == 0).sum()
)

print("\nLabel distribution:")
print(pairs_df["label"].value_counts())

print("\nSample pairs:")
print(pairs_df.head(10).to_string(index=False))

print("\nSaved file:")
print(output_file)

print("\nFace pair preparation completed successfully.")

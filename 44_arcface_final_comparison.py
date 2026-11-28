
import os
import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

project_path = r"D:\CBIR_Project"

tables_path = os.path.join(
    project_path,
    "results",
    "tables"
)

figures_path = os.path.join(
    project_path,
    "results",
    "figures"
)

os.makedirs(tables_path, exist_ok=True)
os.makedirs(figures_path, exist_ok=True)


# --------------------------------------------------
# 2. Load verification results
# --------------------------------------------------

verification_file = os.path.join(
    tables_path,
    "arcface_verification_evaluation.csv"
)

verification_df = pd.read_csv(
    verification_file
)

verification = verification_df.iloc[0]


# --------------------------------------------------
# 3. Load identification results
# --------------------------------------------------

identification_file = os.path.join(
    tables_path,
    "arcface_face_identification_summary.csv"
)

identification_df = pd.read_csv(
    identification_file
)

identification = identification_df.iloc[0]


# --------------------------------------------------
# 4. Load CMC results
# --------------------------------------------------

rank_file = os.path.join(
    tables_path,
    "arcface_rank_k_summary.csv"
)

rank_df = pd.read_csv(rank_file)

rank_values = {}

for _, row in rank_df.iterrows():

    rank = int(row["Rank"])

    accuracy = float(
        row["Identification_Accuracy"]
    )

    rank_values[rank] = accuracy


# --------------------------------------------------
# 5. Create final comparison table
# --------------------------------------------------

comparison_data = [
    {
        "Task": "Face Verification",
        "Metric": "Accuracy",
        "Value": verification["accuracy"]
    },
    {
        "Task": "Face Verification",
        "Metric": "Precision",
        "Value": verification["precision"]
    },
    {
        "Task": "Face Verification",
        "Metric": "Recall",
        "Value": verification["recall"]
    },
    {
        "Task": "Face Verification",
        "Metric": "F1-Score",
        "Value": verification["f1_score"]
    },
    {
        "Task": "Face Verification",
        "Metric": "AUC",
        "Value": verification["auc"]
    },
    {
        "Task": "Face Verification",
        "Metric": "EER",
        "Value": verification["eer"]
    },
    {
        "Task": "Face Identification",
        "Metric": "Rank-1",
        "Value": identification["rank1_accuracy"]
    },
    {
        "Task": "Face Identification",
        "Metric": "Rank-5",
        "Value": rank_values[5]
    },
    {
        "Task": "Face Identification",
        "Metric": "Rank-10",
        "Value": rank_values[10]
    },
    {
        "Task": "Face Identification",
        "Metric": "Rank-20",
        "Value": rank_values[20]
    },
    {
        "Task": "Face Identification",
        "Metric": "Rank-50",
        "Value": rank_values[50]
    }
]

comparison_df = pd.DataFrame(
    comparison_data
)


# --------------------------------------------------
# 6. Save comparison table
# --------------------------------------------------

comparison_file = os.path.join(
    tables_path,
    "arcface_final_comparison.csv"
)

comparison_df.to_csv(
    comparison_file,
    index=False
)


# --------------------------------------------------
# 7. Display results
# --------------------------------------------------

print("\nArcFace Final Performance Comparison")

print("------------------------------------")

print(
    comparison_df.to_string(
        index=False
    )
)


# --------------------------------------------------
# 8. Plot identification Rank-K
# --------------------------------------------------

plt.figure(figsize=(8, 5))

plt.plot(
    rank_df["Rank"],
    rank_df["Identification_Accuracy"],
    marker="o",
    linewidth=2
)

plt.xlabel("Rank")

plt.ylabel("Identification Accuracy")

plt.title("ArcFace Rank-K Identification Performance")

plt.ylim(0, 1.05)

plt.grid(alpha=0.3)

plt.tight_layout()

rank_figure = os.path.join(
    figures_path,
    "arcface_rank_k_comparison.png"
)

plt.savefig(
    rank_figure,
    dpi=300
)

plt.close()


# --------------------------------------------------
# 9. Final output
# --------------------------------------------------

print("\nSaved files:")

print(comparison_file)

print(rank_figure)

print("\nArcFace final comparison completed.")

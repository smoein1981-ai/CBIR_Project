
import os
import pandas as pd
import matplotlib.pyplot as plt

# Project path
project_path = r"D:\CBIR_Project"

# Evaluation files
original_file = os.path.join(
    project_path,
    "results",
    "tables",
    "resnet50_evaluation_summary.csv"
)

finetuned_file = os.path.join(
    project_path,
    "results",
    "tables",
    "resnet50_finetuned_evaluation_summary.csv"
)

# Output folder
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

# Load evaluation results
original_df = pd.read_csv(original_file)
finetuned_df = pd.read_csv(finetuned_file)

# Add model names
original_df["Model"] = "ResNet50"
finetuned_df["Model"] = "ResNet50 Fine-Tuned"

# Combine results
comparison_df = pd.concat(
    [original_df, finetuned_df],
    ignore_index=True
)

# Save comparison table
comparison_file = os.path.join(
    results_path,
    "resnet50_finetuning_comparison.csv"
)

comparison_df.to_csv(
    comparison_file,
    index=False
)

print("\nResNet50 Fine-Tuning Comparison:")
print(comparison_df.to_string(index=False))

# Compare models at K=10
k10_df = comparison_df[
    comparison_df["K"] == 10
].copy()

print("\nComparison at K=10:")
print(k10_df.to_string(index=False))

# Calculate improvement
metrics = [
    "Precision@K",
    "Recall@K",
    "mAP@K"
]

improvements = []

for method in k10_df["method"].unique():

    original = k10_df[
        (k10_df["Model"] == "ResNet50") &
        (k10_df["method"] == method)
    ]

    finetuned = k10_df[
        (k10_df["Model"] == "ResNet50 Fine-Tuned") &
        (k10_df["method"] == method)
    ]

    for metric in metrics:

        old_value = original[metric].iloc[0]
        new_value = finetuned[metric].iloc[0]

        improvement = (new_value - old_value) * 100

        improvements.append({
            "method": method,
            "metric": metric,
            "original": old_value,
            "finetuned": new_value,
            "improvement_percentage_points": improvement
        })

improvement_df = pd.DataFrame(improvements)

improvement_file = os.path.join(
    results_path,
    "resnet50_finetuning_improvements.csv"
)

improvement_df.to_csv(
    improvement_file,
    index=False
)

print("\nFine-Tuning Improvements at K=10:")
print(improvement_df.to_string(index=False))

# Plot comparison charts
for metric in metrics:

    plt.figure(figsize=(10, 6))

    for method in comparison_df["method"].unique():

        for model_name in comparison_df["Model"].unique():

            subset = comparison_df[
                (comparison_df["method"] == method) &
                (comparison_df["Model"] == model_name)
            ].sort_values("K")

            plt.plot(
                subset["K"],
                subset[metric],
                marker="o",
                label=f"{model_name} - {method}"
            )

    plt.title(f"ResNet50 Fine-Tuning Comparison - {metric}")
    plt.xlabel("K")
    plt.ylabel(metric)
    plt.xticks([1, 5, 10])
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    figure_file = os.path.join(
        figures_path,
        f"resnet50_finetuning_{metric.replace('@', '_at_').lower()}.png"
    )

    plt.savefig(figure_file, dpi=300)
    plt.close()

    print("\nChart saved:", figure_file)

print("\nSaved files:")
print(comparison_file)
print(improvement_file)

print("\nComparison completed successfully.")

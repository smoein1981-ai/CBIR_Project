
import os
import pandas as pd
import matplotlib.pyplot as plt

# Project path
project_path = r"D:\CBIR_Project"

tables_path = os.path.join(project_path, "results", "tables")
figures_path = os.path.join(project_path, "results", "figures")

# Load evaluation results
custom_df = pd.read_csv(
    os.path.join(
        tables_path,
        "custom_cnn_no_bn_evaluation_summary.csv"
    )
)

resnet_df = pd.read_csv(
    os.path.join(
        tables_path,
        "resnet50_evaluation_summary.csv"
    )
)

efficientnet_df = pd.read_csv(
    os.path.join(
        tables_path,
        "efficientnet_evaluation_summary.csv"
    )
)

# Add model names
custom_df["Model"] = "Custom CNN"
resnet_df["Model"] = "ResNet50"
efficientnet_df["Model"] = "EfficientNet-B0"

# Combine results
comparison_df = pd.concat(
    [custom_df, resnet_df, efficientnet_df],
    ignore_index=True
)

# Arrange columns
comparison_df = comparison_df[
    [
        "Model",
        "method",
        "K",
        "Precision@K",
        "Recall@K",
        "mAP@K"
    ]
]

# Save comparison table
comparison_path = os.path.join(
    tables_path,
    "three_models_comparison.csv"
)

comparison_df.to_csv(
    comparison_path,
    index=False
)

print("\nComparison of Three Models:")
print(comparison_df.to_string(index=False))


# Compare models at K=10
k10_df = comparison_df[
    comparison_df["K"] == 10
]

metrics = [
    "Precision@K",
    "Recall@K",
    "mAP@K"
]

metric_names = [
    "Precision@10",
    "Recall@10",
    "mAP@10"
]

# Create one chart for each metric
for metric, metric_name in zip(metrics, metric_names):

    pivot_df = k10_df.pivot(
        index="Model",
        columns="method",
        values=metric
    )

    ax = pivot_df.plot(
        kind="bar",
        figsize=(9, 5),
        width=0.7
    )

    ax.set_title(
        f"Model Comparison - {metric_name}"
    )

    ax.set_xlabel("Model")
    ax.set_ylabel("Score")

    ax.set_ylim(0, 1)
    ax.legend(title="Retrieval Method")

    plt.xticks(rotation=0)
    plt.tight_layout()

    figure_path = os.path.join(
        figures_path,
        f"three_models_{metric.lower().replace('@', '_')}.png"
    )

    plt.savefig(
        figure_path,
        dpi=300
    )

    plt.show()
    plt.close()

    print("Chart saved:", figure_path)


print("\nThree-model comparison completed successfully.")
print("Comparison table saved:", comparison_path)


import os
import pandas as pd
import matplotlib.pyplot as plt


# Project path
project_path = r"D:\CBIR_Project"

tables_path = os.path.join(
    project_path, "results", "tables"
)

figures_path = os.path.join(
    project_path, "results", "figures"
)


# Load evaluation results
models_data = {
    "Custom CNN": "custom_cnn_no_bn_evaluation_summary.csv",
    "ResNet50": "resnet50_evaluation_summary.csv",
    "EfficientNet-B0": "efficientnet_evaluation_summary.csv",
    "MobileNetV3": "mobilenetv3_evaluation_summary.csv"
}

all_results = []

for model_name, file_name in models_data.items():

    file_path = os.path.join(tables_path, file_name)

    df = pd.read_csv(file_path)

    df["Model"] = model_name

    all_results.append(df)


# Combine all models
comparison_df = pd.concat(
    all_results,
    ignore_index=True
)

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


# Save complete comparison
comparison_path = os.path.join(
    tables_path,
    "four_models_comparison.csv"
)

comparison_df.to_csv(
    comparison_path,
    index=False
)


print("\nFour Models Comparison:")
print(comparison_df.to_string(index=False))


# Select K=10 and Cosine Similarity
cosine_k10 = comparison_df[
    (comparison_df["K"] == 10) &
    (comparison_df["method"] == "Cosine Similarity")
].copy()


# Save focused comparison
cosine_k10_path = os.path.join(
    tables_path,
    "four_models_cosine_k10.csv"
)

cosine_k10.to_csv(
    cosine_k10_path,
    index=False
)


print("\nCosine Similarity Comparison at K=10:")
print(cosine_k10.to_string(index=False))


# Metrics for plotting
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


# Create separate charts
for metric, metric_name in zip(metrics, metric_names):

    plt.figure(figsize=(9, 5))

    plt.bar(
        cosine_k10["Model"],
        cosine_k10[metric]
    )

    plt.title(
        f"Four Models Comparison - {metric_name}"
    )

    plt.xlabel("Model")
    plt.ylabel("Score")

    plt.ylim(0, 1)

    plt.xticks(rotation=15)

    plt.tight_layout()

    figure_path = os.path.join(
        figures_path,
        f"four_models_{metric.lower().replace('@', '_')}.png"
    )

    plt.savefig(
        figure_path,
        dpi=300
    )

    plt.show()
    plt.close()

    print("Chart saved:", figure_path)


print("\nFour models comparison completed successfully.")

print("\nSaved files:")
print(comparison_path)
print(cosine_k10_path)

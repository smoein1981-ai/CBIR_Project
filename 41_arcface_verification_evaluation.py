
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    roc_auc_score,
    confusion_matrix
)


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

input_file = os.path.join(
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
# 2. Load verification pairs
# --------------------------------------------------

print("Loading verification pairs...")

df = pd.read_csv(input_file)

validation_df = df[
    df["split"] == "validation"
].copy()

test_df = df[
    df["split"] == "test"
].copy()

print("Validation pairs:", len(validation_df))
print("Test pairs:", len(test_df))


# --------------------------------------------------
# 3. Find best threshold using validation
# --------------------------------------------------

print("\nFinding optimal threshold...")

y_validation = validation_df["label"].to_numpy()

scores_validation = validation_df[
    "cosine_similarity"
].to_numpy()

fpr_val, tpr_val, thresholds_val = roc_curve(
    y_validation,
    scores_validation
)

# Youden's J statistic
youden_index = tpr_val - fpr_val

best_index = np.argmax(youden_index)

best_threshold = thresholds_val[best_index]

print("Best threshold:", best_threshold)


# --------------------------------------------------
# 4. Evaluate on independent test identities
# --------------------------------------------------

print("\nEvaluating on test data...")

y_test = test_df["label"].to_numpy()

scores_test = test_df[
    "cosine_similarity"
].to_numpy()

# Similarity >= threshold means same person
y_pred = (
    scores_test >= best_threshold
).astype(int)


# --------------------------------------------------
# 5. Calculate classification metrics
# --------------------------------------------------

accuracy = accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(
    y_test,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    zero_division=0
)

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1]
)

tn, fp, fn, tp = cm.ravel()

test_auc = roc_auc_score(
    y_test,
    scores_test
)

test_fpr, test_tpr, test_thresholds = roc_curve(
    y_test,
    scores_test
)

# Calculate EER using the closest ROC point
fnr = 1 - test_tpr

eer_index = np.argmin(
    np.abs(test_fpr - fnr)
)

eer = (test_fpr[eer_index] + fnr[eer_index]) / 2

eer_threshold = test_thresholds[eer_index]


# --------------------------------------------------
# 6. Save evaluation results
# --------------------------------------------------

results = {
    "threshold": best_threshold,
    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "f1_score": f1,
    "auc": test_auc,
    "eer": eer,
    "eer_threshold": eer_threshold,
    "true_negative": tn,
    "false_positive": fp,
    "false_negative": fn,
    "true_positive": tp
}

results_df = pd.DataFrame([results])

summary_file = os.path.join(
    results_path,
    "arcface_verification_evaluation.csv"
)

results_df.to_csv(
    summary_file,
    index=False
)


# Save test predictions
test_df["predicted_label"] = y_pred

prediction_file = os.path.join(
    embedding_path,
    "arcface_verification_test_predictions.csv"
)

test_df.to_csv(
    prediction_file,
    index=False
)


# --------------------------------------------------
# 7. Plot ROC curve
# --------------------------------------------------

plt.figure(figsize=(8, 6))

plt.plot(
    test_fpr,
    test_tpr,
    label=f"ArcFace (AUC = {test_auc:.4f})"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.xlabel("False Positive Rate")

plt.ylabel("True Positive Rate")

plt.title("ArcFace Face Verification ROC Curve")

plt.legend()

plt.grid(alpha=0.3)

plt.tight_layout()

roc_file = os.path.join(
    figures_path,
    "arcface_verification_roc.png"
)

plt.savefig(
    roc_file,
    dpi=300
)

plt.close()


# --------------------------------------------------
# 8. Plot confusion matrix
# --------------------------------------------------

plt.figure(figsize=(6, 5))

plt.imshow(
    cm,
    interpolation="nearest"
)

plt.title("ArcFace Verification Confusion Matrix")

plt.colorbar()

plt.xticks(
    [0, 1],
    ["Different Person", "Same Person"]
)

plt.yticks(
    [0, 1],
    ["Different Person", "Same Person"]
)

plt.xlabel("Predicted Label")

plt.ylabel("Actual Label")

for i in range(2):
    for j in range(2):
        plt.text(
            j,
            i,
            str(cm[i, j]),
            ha="center",
            va="center",
            color="white"
        )

plt.tight_layout()

cm_file = os.path.join(
    figures_path,
    "arcface_verification_confusion_matrix.png"
)

plt.savefig(
    cm_file,
    dpi=300
)

plt.close()


# --------------------------------------------------
# 9. Display final results
# --------------------------------------------------

print("\nArcFace Face Verification Evaluation")

print("------------------------------------")

print(f"Threshold: {best_threshold:.6f}")

print(f"Accuracy:  {accuracy:.4f}")

print(f"Precision: {precision:.4f}")

print(f"Recall:    {recall:.4f}")

print(f"F1-Score:  {f1:.4f}")

print(f"AUC:       {test_auc:.4f}")

print(f"EER:       {eer:.4f}")

print(f"EER Threshold: {eer_threshold:.6f}")

print("\nConfusion Matrix:")

print(cm)

print("\nSaved files:")

print(summary_file)
print(prediction_file)
print(roc_file)
print(cm_file)

print("\nArcFace verification evaluation completed.")

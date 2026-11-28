
import os
import pandas as pd
import matplotlib.pyplot as plt

# Project path
project_path = r"D:\CBIR_Project"

# Load training histories
no_bn_path = os.path.join(
    project_path, "results", "tables",
    "custom_cnn_no_bn_history.csv"
)

bn_path = os.path.join(
    project_path, "results", "tables",
    "custom_cnn_bn_history.csv"
)

bn_lr_path = os.path.join(
    project_path, "results", "tables",
    "custom_cnn_bn_lr0001_history.csv"
)

no_bn = pd.read_csv(no_bn_path)
bn = pd.read_csv(bn_path)
bn_lr = pd.read_csv(bn_lr_path)

# Create figure directory
figure_path = os.path.join(
    project_path, "results", "figures"
)

os.makedirs(figure_path, exist_ok=True)

# ---------------------------------
# Compare Accuracy
# ---------------------------------

plt.figure(figsize=(11, 6))

plt.plot(
    no_bn["epoch"],
    no_bn["train_accuracy"],
    marker="o",
    label="CNN Train Accuracy"
)

plt.plot(
    no_bn["epoch"],
    no_bn["val_accuracy"],
    marker="o",
    label="CNN Validation Accuracy"
)

plt.plot(
    bn["epoch"],
    bn["train_accuracy"],
    marker="s",
    label="CNN with BN (LR=0.001) Train Accuracy"
)

plt.plot(
    bn["epoch"],
    bn["val_accuracy"],
    marker="s",
    label="CNN with BN (LR=0.001) Validation Accuracy"
)

plt.plot(
    bn_lr["epoch"],
    bn_lr["train_accuracy"],
    marker="^",
    label="CNN with BN (LR=0.0001) Train Accuracy"
)

plt.plot(
    bn_lr["epoch"],
    bn_lr["val_accuracy"],
    marker="^",
    label="CNN with BN (LR=0.0001) Validation Accuracy"
)

plt.title("Accuracy Comparison of CNN Models")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.legend()
plt.grid(True)

plt.savefig(
    os.path.join(
        figure_path,
        "cnn_accuracy_comparison.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ---------------------------------
# Compare Loss
# ---------------------------------

plt.figure(figsize=(11, 6))

plt.plot(
    no_bn["epoch"],
    no_bn["train_loss"],
    marker="o",
    label="CNN Train Loss"
)

plt.plot(
    no_bn["epoch"],
    no_bn["val_loss"],
    marker="o",
    label="CNN Validation Loss"
)

plt.plot(
    bn["epoch"],
    bn["train_loss"],
    marker="s",
    label="CNN with BN (LR=0.001) Train Loss"
)

plt.plot(
    bn["epoch"],
    bn["val_loss"],
    marker="s",
    label="CNN with BN (LR=0.001) Validation Loss"
)

plt.plot(
    bn_lr["epoch"],
    bn_lr["train_loss"],
    marker="^",
    label="CNN with BN (LR=0.0001) Train Loss"
)

plt.plot(
    bn_lr["epoch"],
    bn_lr["val_loss"],
    marker="^",
    label="CNN with BN (LR=0.0001) Validation Loss"
)

plt.title("Loss Comparison of CNN Models")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.savefig(
    os.path.join(
        figure_path,
        "cnn_loss_comparison.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("CNN comparison plots saved successfully.")

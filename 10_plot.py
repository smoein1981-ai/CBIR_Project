
import os
import pandas as pd
import matplotlib.pyplot as plt

# Project path
project_path = r"D:\CBIR_Project"

# Load training history
history_path = os.path.join(
    project_path,
    "results",
    "tables",
    "custom_cnn_no_bn_history.csv"
)

df = pd.read_csv(history_path)

# Create output directory
figure_path = os.path.join(
    project_path, "results", "figures"
)

os.makedirs(figure_path, exist_ok=True)

# Plot accuracy
plt.figure(figsize=(8, 5))

plt.plot(
    df["epoch"],
    df["train_accuracy"],
    marker="o",
    label="Training Accuracy"
)

plt.plot(
    df["epoch"],
    df["val_accuracy"],
    marker="o",
    label="Validation Accuracy"
)

plt.title("Custom CNN - Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.legend()
plt.grid(True)

plt.savefig(
    os.path.join(figure_path, "custom_cnn_no_bn_accuracy.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# Plot loss
plt.figure(figsize=(8, 5))

plt.plot(
    df["epoch"],
    df["train_loss"],
    marker="o",
    label="Training Loss"
)

plt.plot(
    df["epoch"],
    df["val_loss"],
    marker="o",
    label="Validation Loss"
)

plt.title("Custom CNN - Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.savefig(
    os.path.join(figure_path, "custom_cnn_no_bn_loss.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Training history plots saved successfully")

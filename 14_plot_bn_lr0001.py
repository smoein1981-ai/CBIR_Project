import os
import pandas as pd
import matplotlib.pyplot as plt


project_path = r"D:\CBIR_Project"

history_path = os.path.join(
    project_path,
    "results",
    "tables",
    "custom_cnn_bn_lr0001_history.csv"
)

figure_dir = os.path.join(
    project_path,
    "results",
    "figures"
)

os.makedirs(figure_dir, exist_ok=True)

history = pd.read_csv(history_path)

epochs = history["epoch"]

# Accuracy Plot
plt.figure(figsize=(8, 5))

plt.plot(
    epochs,
    history["train_accuracy"],
    marker="o",
    label="Train Accuracy"
)

plt.plot(
    epochs,
    history["val_accuracy"],
    marker="o",
    label="Validation Accuracy"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.title("Custom CNN with Batch Normalization (LR=0.0001)")
plt.legend()
plt.grid(True)

plt.savefig(
    os.path.join(figure_dir, "custom_cnn_bn_lr0001_accuracy.png")
)

plt.close()


# Loss Plot
plt.figure(figsize=(8, 5))

plt.plot(
    epochs,
    history["train_loss"],
    marker="o",
    label="Train Loss"
)

plt.plot(
    epochs,
    history["val_loss"],
    marker="o",
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Custom CNN with Batch Normalization (LR=0.0001)")
plt.legend()
plt.grid(True)

plt.savefig(
    os.path.join(figure_dir, "custom_cnn_bn_lr0001_loss.png")
)

plt.close()

print("Plots saved successfully.")
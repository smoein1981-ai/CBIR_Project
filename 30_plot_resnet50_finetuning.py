
import os
import pandas as pd
import matplotlib.pyplot as plt

# Project path
project_path = r"D:\CBIR_Project"

# Input file
history_path = os.path.join(
    project_path,
    "results",
    "tables",
    "resnet50_finetuning_history.csv"
)

# Output folder
figures_path = os.path.join(
    project_path,
    "results",
    "figures"
)

os.makedirs(figures_path, exist_ok=True)

# Load training history
history = pd.read_csv(history_path)

print("Training history:")
print(history)

# Accuracy plot
plt.figure(figsize=(8, 5))

plt.plot(
    history["epoch"],
    history["train_accuracy"],
    marker="o",
    label="Training Accuracy"
)

plt.plot(
    history["epoch"],
    history["val_accuracy"],
    marker="o",
    label="Validation Accuracy"
)

plt.title("ResNet50 Fine-Tuning Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.xticks(history["epoch"])
plt.legend()
plt.grid(True)

plt.savefig(
    os.path.join(figures_path, "resnet50_finetuning_accuracy.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# Loss plot
plt.figure(figsize=(8, 5))

plt.plot(
    history["epoch"],
    history["train_loss"],
    marker="o",
    label="Training Loss"
)

plt.plot(
    history["epoch"],
    history["val_loss"],
    marker="o",
    label="Validation Loss"
)

plt.title("ResNet50 Fine-Tuning Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.xticks(history["epoch"])
plt.legend()
plt.grid(True)

plt.savefig(
    os.path.join(figures_path, "resnet50_finetuning_loss.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nFine-Tuning plots saved successfully.")

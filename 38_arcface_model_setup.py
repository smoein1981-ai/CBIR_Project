
import os
from insightface.app import FaceAnalysis

# Project path
project_path = r"D:\CBIR_Project"

# Save pretrained model inside project
model_root = os.path.join(
    project_path,
    "models",
    "insightface"
)

os.makedirs(model_root, exist_ok=True)

print("Loading ArcFace model...")
print("Model: buffalo_l")
print("Device: CPU")

# Initialize FaceAnalysis
app = FaceAnalysis(
    name="buffalo_l",
    root=model_root,
    providers=["CPUExecutionProvider"]
)

# Prepare model
app.prepare(
    ctx_id=0,
    det_size=(640, 640)
)

print("\nLoaded models:")

for model_name, model in app.models.items():
    print("-", model_name)

print("\nArcFace model loaded successfully.")

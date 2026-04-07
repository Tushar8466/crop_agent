import gradio as gr
from PIL import Image
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms

# -----------------------------
# 1. CONFIG
# -----------------------------
NUM_CLASSES = 16   # MUST match training

# -----------------------------
# 2. MODEL DEFINITION
# -----------------------------
model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)

# -----------------------------
# 3. LOAD MODEL WEIGHTS
# -----------------------------
state_dict = torch.load("model.pth", map_location="cpu")
model.load_state_dict(state_dict)
model.eval()

# -----------------------------
# 4. CLASS LABELS (EXACT ORDER)
# -----------------------------
classes = [
    "Pepper__bell___Bacterial_spot",
    "Pepper__bell___healthy",
    "PlantVillage",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Tomato_Bacterial_spot",
    "Tomato_Early_blight",
    "Tomato_Late_blight",
    "Tomato_Leaf_Mold",
    "Tomato_Septoria_leaf_spot",
    "Tomato_Spider_mites",
    "Tomato_Target_Spot",
    "Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato_mosaic_virus",
    "Tomato_healthy"
]

# -----------------------------
# 5. IMAGE PREPROCESSING
# -----------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# -----------------------------
# 6. PREDICTION FUNCTION
# -----------------------------
def predict(image):
    try:
        # Convert image
        image = image.convert("RGB")
        image = transform(image).unsqueeze(0)

        # Model inference
        with torch.no_grad():
            output = model(image)
            probs = torch.softmax(output, dim=1)

            pred_idx = torch.argmax(probs).item()
            confidence = torch.max(probs).item()

        # Format output
        label = classes[pred_idx]

        return f"""
🌿 Prediction: {label}
📊 Confidence: {round(confidence * 100, 2)}%
"""

    except Exception as e:
        return f"Error: {str(e)}"

# -----------------------------
# 7. GRADIO UI
# -----------------------------
demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil"),
    outputs="text",
    title="🌱 Crop Disease Detector",
    description="Upload a leaf image to detect plant disease",
)

# -----------------------------
# 8. RUN
# -----------------------------
if __name__ == "__main__":
    demo.launch()
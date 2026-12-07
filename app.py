import json
import os
import gradio as gr
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms

# Load class names from classes.json
with open("classes.json", "r", encoding="utf-8") as f:
    classes = json.load(f)

# Build MobileNetV2 architecture matching the number of classes
model = models.mobilenet_v2(weights=None)
model.classifier[1] = nn.Linear(model.last_channel, len(classes))

# Load trained weights from waste_model.pth
state_dict = torch.load("waste_model.pth", map_location="cpu")
if isinstance(state_dict, dict) and "state_dict" in state_dict:
    state_dict = state_dict["state_dict"]
model.load_state_dict(state_dict)
model.eval()

# Image preprocessing pipeline
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

disposal_tips = {
    "Cardboard": "Flatten dry cardboard boxes and place them in the Paper/Cardboard recycling bin.",
    "Food Organics": "Dispose in the Green/Organic compost bin (avoid plastic bags unless certified compostable).",
    "Glass": "Rinse bottles and jars and place them in the Glass recycling bin.",
    "Metal": "Rinse cans and tins and place them in the Metal/Dry recyclables bin.",
}


def classify_waste(image: Image.Image):
    if image is None:
        return {}, "Please upload an image first."

    img = image.convert("RGB")
    tensor = transform(img).unsqueeze(0)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0]

    confidences = {
        classes[i]: float(probs[i]) for i in range(len(classes))
    }
    top_idx = int(torch.argmax(probs))
    top_class = classes[top_idx]
    tip = disposal_tips.get(
        top_class, "Follow local waste segregation guidelines."
    )

    return (
        confidences,
        f"**Predicted Category:** {top_class}\n\n**Disposal Guidance:** {tip}",
    )


demo = gr.Interface(
    fn=classify_waste,
    inputs=gr.Image(type="pil", label="Upload Waste Image"),
    outputs=[
        gr.Label(num_top_classes=len(classes), label="Prediction Confidence"),
        gr.Markdown(label="EcoSort Guidance"),
    ],
    title="EcoSort AI — Smart Waste Classifier",
    description="Upload a photo of waste to classify it and view disposal guidance.",
)

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860)),
    )

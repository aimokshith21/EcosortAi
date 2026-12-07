import json
import os
from pathlib import Path

import gradio as gr
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

# Keep CPU thread count low to stay well within Render's 512 MB free RAM limit
torch.set_num_threads(1)
DEVICE = torch.device("cpu")

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "waste_model.pth"
CLASSES_PATH = BASE_DIR / "classes.json"
EXAMPLES_DIR = BASE_DIR / "examples"

# Update these keys to match the exact class names in classes.json
DUSTBIN_INFO = {
    "plastic": (
        "Blue Dustbin (Dry / Recyclable)",
        "Rinse out food or liquid residue and flatten bottles or containers before tossing.",
    ),
    "paper": (
        "Blue Dustbin (Dry / Recyclable)",
        "Keep clean and dry for recycling; avoid heavily oiled or food-stained paper.",
    ),
    "cardboard": (
        "Blue Dustbin (Dry / Recyclable)",
        "Flatten boxes and remove tape or food grease before recycling.",
    ),
    "glass": (
        "Blue Dustbin (Dry / Recyclable)",
        "Rinse jars and bottles carefully; wrap broken glass safely if required locally.",
    ),
    "metal": (
        "Blue Dustbin (Dry / Recyclable)",
        "Rinse cans and tins; avoid sharp edges and place in dry recyclables.",
    ),
    "organic": (
        "Green Dustbin (Wet / Biodegradable)",
        "Dispose of food scraps, fruit/vegetable peels, and compostable organic waste.",
    ),
    "biodegradable": (
        "Green Dustbin (Wet / Biodegradable)",
        "Put kitchen waste, leftovers, and natural biodegradable items in the wet bin.",
    ),
    "hazardous": (
        "Red Dustbin (Hazardous / Special)",
        "Keep away from regular dry and wet waste; follow local hazardous waste rules.",
    ),
    "e-waste": (
        "Red / Special E-Waste Collection",
        "Do not mix batteries, wires, or electronics with household trash; use an e-waste drop-off.",
    ),
    "trash": (
        "Black / Non-Recyclable Bin",
        "For mixed or non-recyclable items that cannot go into dry or wet sorting.",
    ),
}

DEFAULT_BIN = (
    "Check Local Sorting Guidelines",
    "Separate dry recyclables, wet biodegradable waste, and hazardous items per local rules.",
)


def load_classes(path: Path) -> list[str]:
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        # Supports {"0": "plastic", "1": "paper"} or {"plastic": 0, ...}
        if all(str(k).isdigit() for k in data.keys()):
            return [data[str(i)] for i in range(len(data))]
        return list(data.keys())
    if isinstance(data, list):
        return [str(item) for item in data]
    return []


def build_model(num_classes: int) -> nn.Module:
    # Change resnet18 if your waste_model.pth was trained with another torchvision model
    model = models.resnet18(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def load_classifier():
    class_names = load_classes(CLASSES_PATH)
    if not class_names:
        raise FileNotFoundError("classes.json was not found or is empty.")
    if not MODEL_PATH.exists():
        raise FileNotFoundError("waste_model.pth was not found in the project root.")

    model = build_model(len(class_names))
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)

    if isinstance(checkpoint, dict):
        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict, strict=False)
    model.to(DEVICE)
    model.eval()
    return model, class_names


MODEL, CLASS_NAMES = load_classifier()

TRANSFORM = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)


def format_dustbin_guidance(label: str, confidence: float) -> str:
    key = label.strip().lower()
    bin_name, tip = DUSTBIN_INFO.get(key, DEFAULT_BIN)
    pct = round(confidence * 100, 1)
    return (
        f"### Recommended Dustbin: {bin_name}\n\n"
        f"**Predicted Category:** `{label}` ({pct}% confidence)\n\n"
        f"**Disposal Guidance:** {tip}"
    )


def predict_waste(image: Image.Image | None):
    if image is None:
        return {}, "### No Image Provided\nUpload a photo or click one of the example images below."

    rgb_image = image.convert("RGB")
    tensor = TRANSFORM(rgb_image).unsqueeze(0).to(DEVICE)

    with torch.inference_mode():
        logits = MODEL(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().tolist()

    confidences = {
        CLASS_NAMES[i]: float(probs[i]) for i in range(min(len(CLASS_NAMES), len(probs)))
    }
    top_label = max(confidences, key=confidences.get)
    top_conf = confidences[top_label]
    guidance_md = format_dustbin_guidance(top_label, top_conf)
    return confidences, guidance_md


def get_example_images() -> list[str]:
    if not EXAMPLES_DIR.exists():
        return []
    valid_exts = {".jpg", ".jpeg", ".png", ".webp"}
    files = sorted(
        str(p)
        for p in EXAMPLES_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in valid_exts
    )
    return files[:4]


DESCRIPTION = (
    "Upload a photo of waste to classify it, view confidence scores, and check recommended dustbin guidance.\n\n"
    "*Note: On Render's free tier, the first request after inactivity may take around 50 seconds to wake up.*"
)

with gr.Blocks(title="EcoSort AI — Smart Waste Classifier") as demo:
    gr.Markdown("# EcoSort AI — Smart Waste Classifier")
    gr.Markdown(DESCRIPTION)

    with gr.Row():
        with gr.Column():
            image_input = gr.Image(type="pil", label="Upload Waste Image")
            with gr.Row():
                clear_btn = gr.ClearButton([image_input], value="Clear")
                submit_btn = gr.Button("Submit", variant="primary")

        with gr.Column():
            confidence_output = gr.Label(num_top_classes=3, label="Prediction Confidence")
            disposal_output = gr.Markdown(
                "### Dustbin & Disposal Guidance\nSubmit an image to see which dustbin to use."
            )

    example_files = get_example_images()
    if example_files:
        gr.Examples(
            examples=example_files,
            inputs=image_input,
            outputs=[confidence_output, disposal_output],
            fn=predict_waste,
            cache_examples=False,
        )

    submit_btn.click(
        fn=predict_waste,
        inputs=image_input,
        outputs=[confidence_output, disposal_output],
    )
    image_input.upload(
        fn=predict_waste,
        inputs=image_input,
        outputs=[confidence_output, disposal_output],
    )

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    demo.launch(server_name="0.0.0.0", server_port=port)

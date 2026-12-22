import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# Diabetic Retinopathy grades
CLASS_NAMES = [
    "No DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative DR",
]

NUM_CLASSES = len(CLASS_NAMES)
IMAGE_SIZE = 224

def build_model(pretrained=True):
    """EfficientNet-B0 with a custom classification head."""
    weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = models.efficientnet_b0(weights=weights)

    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, NUM_CLASSES),
    )
    return model

def get_transforms(train=False):
    if train:
        return transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

def load_model(weights_path, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(pretrained=False)
    state_dict = torch.load(weights_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, device

@torch.no_grad()
def predict_image(model, image_path, device):
    image = Image.open(image_path).convert("RGB")
    tensor = get_transforms(train=False)(image).unsqueeze(0).to(device)

    outputs = model(tensor)
    probabilities = torch.softmax(outputs, dim=1)[0]
    confidence, predicted = torch.max(probabilities, dim=0)

    return {
        "grade": int(predicted.item()),
        "label": CLASS_NAMES[predicted.item()],
        "confidence": round(float(confidence.item()) * 100, 2),
        "probabilities": {
            CLASS_NAMES[i]: round(float(probabilities[i].item()) * 100, 2)
            for i in range(NUM_CLASSES)
        },
    }

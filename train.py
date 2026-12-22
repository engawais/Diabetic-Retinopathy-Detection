import os
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from PIL import Image

from model import build_model, get_transforms, CLASS_NAMES

# Dataset: APTOS 2019 Blindness Detection
TRAIN_CSV = "data/train.csv"
IMAGE_DIR = "data/train_images"
MODEL_PATH = "models/efficientnet_dr.pth"

BATCH_SIZE = 32
EPOCHS = 25
LEARNING_RATE = 1e-4

class RetinopathyDataset(Dataset):
    def __init__(self, dataframe, image_dir, transform=None):
        self.data = dataframe.reset_index(drop=True)
        self.image_dir = image_dir
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data.iloc[index]
        image_path = os.path.join(self.image_dir, row["id_code"] + ".png")
        image = Image.open(image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, int(row["diagnosis"])

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)

@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    all_labels, all_predictions = [], []

    for images, labels in loader:
        outputs = model(images.to(device))
        predictions = torch.argmax(outputs, dim=1).cpu().numpy()
        all_predictions.extend(predictions)
        all_labels.extend(labels.numpy())

    return accuracy_score(all_labels, all_predictions), all_labels, all_predictions

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    dataframe = pd.read_csv(TRAIN_CSV)
    train_df, val_df = train_test_split(
        dataframe, test_size=0.2, random_state=42,
        stratify=dataframe["diagnosis"],
    )

    train_loader = DataLoader(
        RetinopathyDataset(train_df, IMAGE_DIR, get_transforms(train=True)),
        batch_size=BATCH_SIZE, shuffle=True,
    )
    val_loader = DataLoader(
        RetinopathyDataset(val_df, IMAGE_DIR, get_transforms(train=False)),
        batch_size=BATCH_SIZE,
    )

    model = build_model(pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", patience=3, factor=0.5
    )

    best_accuracy = 0.0
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

    for epoch in range(EPOCHS):
        loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        accuracy, labels, predictions = validate(model, val_loader, device)
        scheduler.step(accuracy)

        print(f"Epoch {epoch + 1}/{EPOCHS} | Loss: {loss:.4f} | Val Accuracy: {accuracy * 100:.2f}%")

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            torch.save(model.state_dict(), MODEL_PATH)
            print(f"  Best model saved ({best_accuracy * 100:.2f}%)")

    print("\nClassification Report:")
    print(classification_report(labels, predictions, target_names=CLASS_NAMES))
    print(f"Best validation accuracy: {best_accuracy * 100:.2f}%")

if __name__ == "__main__":
    main()

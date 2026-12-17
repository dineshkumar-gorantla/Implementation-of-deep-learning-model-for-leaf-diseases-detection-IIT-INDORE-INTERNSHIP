import os
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as T
from torchvision import datasets, models
from torch.utils.data import DataLoader
from tqdm import tqdm

# -----------------------------
# Device
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# -----------------------------
# Model (VGG16)
# -----------------------------
def get_vgg16_model(num_classes=2, pretrained=False):
    model = models.vgg16(pretrained=pretrained)

    model.classifier[6] = nn.Linear(
        model.classifier[6].in_features,
        num_classes
    )

    return model

# -----------------------------
# Transforms
# -----------------------------
train_transforms = T.Compose([
    T.Resize((224, 224)),
    T.RandomHorizontalFlip(),
    T.ToTensor()
])

test_transforms = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor()
])

# -----------------------------
# Dataloaders
# -----------------------------
def get_dataloaders(data_dir, batch_size=32):
    train_data = datasets.ImageFolder(os.path.join(data_dir, "train"), transform=train_transforms)
    val_data   = datasets.ImageFolder(os.path.join(data_dir, "val"), transform=test_transforms)
    test_data  = datasets.ImageFolder(os.path.join(data_dir, "test"), transform=test_transforms)

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_data, batch_size=batch_size, shuffle=False)
    test_loader  = DataLoader(test_data, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader, train_data.class_to_idx

# -----------------------------
# Train
# -----------------------------
def train(model, train_loader, val_loader, epochs=10, lr=0.0001):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        print(f"\nEpoch [{epoch+1}/{epochs}]")

        model.train()
        running_loss = 0
        correct = 0
        total = 0

        loop = tqdm(train_loader)

        for images, labels in loop:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, preds = torch.max(outputs, 1)

            correct += (preds == labels).sum().item()
            total += labels.size(0)

            loop.set_postfix(loss=loss.item())

        train_acc = 100 * correct / total
        print(f"Train Loss: {running_loss/len(train_loader):.4f} | Train Acc: {train_acc:.2f}%")

        # Validation
        model.eval()
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, preds = torch.max(outputs, 1)

                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        val_acc = 100 * val_correct / val_total
        print(f"Validation Acc: {val_acc:.2f}%")

# -----------------------------
# Test
# -----------------------------
def test(model, test_loader):
    print("\nTesting Model...")
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)

            correct += (preds == labels).sum().item()
            total += labels.size(0)

    print(f"Test Accuracy: {100 * correct / total:.2f}%")

# -----------------------------
# Main
# -----------------------------
def main():
    data_dir = "dataset_split"
    batch_size = 32
    epochs = 10
    lr = 0.0001

    train_loader, val_loader, test_loader, class_to_idx = get_dataloaders(data_dir, batch_size)

    # IMPORTANT FIX
    num_classes = len(class_to_idx)
    print("Class mapping:", class_to_idx)
    print("Number of classes:", num_classes)

    # Instantiate VGG16 from scratch (no pretrained weights)
    model = get_vgg16_model(num_classes=num_classes, pretrained=False)
    model = model.to(device)

    train(model, train_loader, val_loader, epochs=epochs, lr=lr)
    test(model, test_loader)

if __name__ == "__main__":
    main()

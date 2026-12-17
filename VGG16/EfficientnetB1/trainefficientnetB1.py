# train_efficientnet_b1_custom.py
import os
import json
import time
from datetime import datetime, timedelta
import glob
import shutil

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as T
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, classification_report, confusion_matrix,
)
from contextlib import nullcontext


########################################
# 1. EfficientNet-like CNN (B1)        #
########################################
class SqueezeExcite(nn.Module):
    def __init__(self, in_channels, reduction=4):
        super(SqueezeExcite, self).__init__()
        squeezed_channels = max(1, in_channels // reduction)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, squeezed_channels, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(squeezed_channels, in_channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        scale = self.se(x)
        return x * scale


class MBConvBlock(nn.Module):
    """Mobile Inverted Bottleneck Convolution with SE and residual."""

    def __init__(
        self,
        in_channels,
        out_channels,
        expand_ratio,
        kernel_size,
        stride,
        se_reduction=4,
        drop_connect_rate=0.0,
    ):
        super(MBConvBlock, self).__init__()
        self.stride = stride
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.drop_connect_rate = drop_connect_rate

        hidden_dim = in_channels * expand_ratio
        self.use_residual = self.stride == 1 and in_channels == out_channels

        layers = []

        # 1) Expansion conv
        if expand_ratio != 1:
            layers.append(
                nn.Conv2d(in_channels, hidden_dim, kernel_size=1, bias=False)
            )
            layers.append(nn.BatchNorm2d(hidden_dim))
            layers.append(nn.SiLU(inplace=True))

        # 2) Depthwise conv
        layers.append(
            nn.Conv2d(
                hidden_dim if expand_ratio != 1 else in_channels,
                hidden_dim if expand_ratio != 1 else in_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=kernel_size // 2,
                groups=hidden_dim if expand_ratio != 1 else in_channels,
                bias=False,
            )
        )
        layers.append(
            nn.BatchNorm2d(hidden_dim if expand_ratio != 1 else in_channels)
        )
        layers.append(nn.SiLU(inplace=True))

        self.conv_dw = nn.Sequential(*layers)

        # 3) Squeeze-and-Excitation
        self.se = SqueezeExcite(
            in_channels=hidden_dim if expand_ratio != 1 else in_channels,
            reduction=se_reduction,
        )

        # 4) Projection conv
        self.project_conv = nn.Sequential(
            nn.Conv2d(
                hidden_dim if expand_ratio != 1 else in_channels,
                out_channels,
                kernel_size=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
        )

    def drop_connect(self, x):
        if not self.training or self.drop_connect_rate == 0.0:
            return x
        keep_prob = 1.0 - self.drop_connect_rate
        batch_size = x.shape[0]
        random_tensor = keep_prob + torch.rand(
            [batch_size, 1, 1, 1], dtype=x.dtype, device=x.device
        )
        binary_mask = torch.floor(random_tensor)
        x = x / keep_prob * binary_mask
        return x

    def forward(self, x):
        identity = x

        out = self.conv_dw(x)
        out = self.se(out)
        out = self.project_conv(out)

        if self.use_residual:
            out = self.drop_connect(out)
            out = out + identity

        return out


class MyEfficientNetB1(nn.Module):
    """EfficientNet-B1-like model constructed from scratch using MBConv blocks."""

    def __init__(self, num_classes=1000, dropout=0.5, drop_connect_rate=0.2):
        super(MyEfficientNetB1, self).__init__()

        # Stem
        out_channels = 32
        self.stem = nn.Sequential(
            nn.Conv2d(
                3,
                out_channels,
                kernel_size=3,
                stride=2,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )
        in_channels = out_channels

        # Simplified EfficientNet-B1-like block configuration:
        # (expand_ratio, channels, num_blocks, stride, kernel_size)
        block_configs = [
            (1, 16, 2, 1, 3),
            (6, 24, 3, 2, 3),
            (6, 40, 3, 2, 5),
            (6, 80, 4, 2, 3),
            (6, 112, 4, 1, 5),
            (6, 192, 5, 2, 5),
            (6, 320, 2, 1, 3),
        ]

        blocks = []
        total_blocks = sum(c[2] for c in block_configs)
        block_idx = 0

        for (expand_ratio, c, num_blocks, stride, k) in block_configs:
            for b in range(num_blocks):
                block_stride = stride if b == 0 else 1
                drop_rate = drop_connect_rate * float(block_idx) / total_blocks
                blocks.append(
                    MBConvBlock(
                        in_channels=in_channels,
                        out_channels=c,
                        expand_ratio=expand_ratio,
                        kernel_size=k,
                        stride=block_stride,
                        se_reduction=4,
                        drop_connect_rate=drop_rate,
                    )
                )
                in_channels = c
                block_idx += 1

        self.blocks = nn.Sequential(*blocks)

        # Head
        head_channels = 1280
        self.head = nn.Sequential(
            nn.Conv2d(in_channels, head_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(head_channels),
            nn.SiLU(inplace=True),
        )

        self.avgpool = nn.AdaptiveAvgPool2d(1)

        # Classifier
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(head_channels, num_classes),
        )

        # Initialization
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = self.head(x)
        x = self.avgpool(x)
        x = self.classifier(x)
        return x


def get_efficientnet_b1_model(num_classes=1000, dropout=0.5):
    model = MyEfficientNetB1(num_classes=num_classes, dropout=dropout)
    return model


#############################################
# Helper: Compute Model Statistics Function #
#############################################
def compute_model_statistics(model, input_size=(3, 224, 224), device="cpu"):
    try:
        from ptflops import get_model_complexity_info

        with torch.cuda.device(0) if device == "cuda" else nullcontext():
            flops, ptflops_params = get_model_complexity_info(
                model,
                input_size,
                as_strings=True,
                print_per_layer_stat=False,
                verbose=False,
            )
    except ImportError:
        flops, ptflops_params = "N/A", "N/A"
        print("ptflops package not found. Skipping FLOPs calculation.")

    total_params = sum(p.numel() for p in model.parameters())
    estimated_memory_usage_bytes = total_params * 4

    dummy_input = torch.randn(1, *input_size).to(device)
    model.eval()
    with torch.no_grad():
        for _ in range(10):
            _ = model(dummy_input)
    start_time = time.time()
    with torch.no_grad():
        for _ in range(100):
            _ = model(dummy_input)
    end_time = time.time()
    avg_inference_time = (end_time - start_time) / 100

    stats = {
        "flops": flops,
        "ptflops_params": ptflops_params,
        "total_params": total_params,
        "estimated_memory_usage_bytes": estimated_memory_usage_bytes,
        "avg_inference_time_seconds": avg_inference_time,
    }
    return stats


#########################################
# Define Data Transforms and DataLoaders #
#########################################
train_transform = T.Compose(
    [
        T.Resize((256, 256)),
        T.RandomResizedCrop(224, scale=(0.8, 1.0)),
        T.RandomHorizontalFlip(p=0.5),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)

eval_transform = T.Compose(
    [
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)

# Point to the dataset directory (adjust if needed)
data_dir = r"C:\Users\dines\Downloads\VGG16\VGG16\EfficientnetB1\data"

# Create dataset
full_dataset = ImageFolder(root=data_dir, transform=eval_transform)

# Get class information
num_classes = len(full_dataset.classes)
class_names = full_dataset.classes
print(f"Number of classes detected: {num_classes}")
print(f"Classes: {class_names}")

# Split into train / val / test (70%, 20%, 10%)
train_size = int(0.7 * len(full_dataset))
val_size = int(0.2 * len(full_dataset))
test_size = len(full_dataset) - train_size - val_size

train_set, val_set, test_set = torch.utils.data.random_split(
    full_dataset,
    [train_size, val_size, test_size],
    generator=torch.Generator().manual_seed(42),
)

# Apply transforms
train_set.dataset.transform = train_transform

train_loader = DataLoader(
    train_set,
    batch_size=32,
    shuffle=True,
    num_workers=0,
    pin_memory=torch.cuda.is_available(),
)
val_loader = DataLoader(
    val_set,
    batch_size=32,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available(),
)
test_loader = DataLoader(
    test_set,
    batch_size=32,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available(),
)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


#########################################
# Enhanced Metrics Calculation Function  #
#########################################
def calculate_metrics(y_true, y_pred, y_score=None):
    metrics = {}
    metrics["accuracy"] = accuracy_score(y_true, y_pred)
    metrics["top1_accuracy"] = metrics["accuracy"]

    if y_score is not None and y_score.shape[1] >= 3:
        top3_correct = 0
        for i, true_label in enumerate(y_true):
            top3_indices = np.argsort(y_score[i])[::-1][:3]
            if true_label in top3_indices:
                top3_correct += 1
        metrics["top3_accuracy"] = top3_correct / len(y_true)
    else:
        metrics["top3_accuracy"] = (
            metrics["accuracy"]
            if (y_score is not None and y_score.shape[1] < 3)
            else None
        )

    metrics["precision_micro"] = precision_score(
        y_true, y_pred, average="micro", zero_division=0
    )
    metrics["precision_macro"] = precision_score(
        y_true, y_pred, average="macro", zero_division=0
    )
    metrics["precision_weighted"] = precision_score(
        y_true, y_pred, average="weighted", zero_division=0
    )
    metrics["recall_micro"] = recall_score(
        y_true, y_pred, average="micro", zero_division=0
    )
    metrics["recall_macro"] = recall_score(
        y_true, y_pred, average="macro", zero_division=0
    )
    metrics["recall_weighted"] = recall_score(
        y_true, y_pred, average="weighted", zero_division=0
    )
    metrics["f1_micro"] = f1_score(
        y_true, y_pred, average="micro", zero_division=0
    )
    metrics["f1_macro"] = f1_score(
        y_true, y_pred, average="macro", zero_division=0
    )
    metrics["f1_weighted"] = f1_score(
        y_true, y_pred, average="weighted", zero_division=0
    )

    if y_score is not None:
        try:
            classes = np.unique(y_true)
            y_true_onehot = np.zeros((len(y_true), len(classes)))
            for i, val in enumerate(y_true):
                y_true_onehot[i, val] = 1
            metrics["auc_micro"] = roc_auc_score(
                y_true_onehot, y_score, average="micro", multi_class="ovr"
            )
            metrics["auc_macro"] = roc_auc_score(
                y_true_onehot, y_score, average="macro", multi_class="ovr"
            )
            metrics["auc_weighted"] = roc_auc_score(
                y_true_onehot, y_score, average="weighted", multi_class="ovr"
            )
        except Exception as e:
            print(f"Warning: Could not calculate AUC metrics: {e}")
            metrics["auc_micro"] = metrics["auc_macro"] = metrics["auc_weighted"] = None

    return metrics


#########################################
# Checkpointing helpers                 #
#########################################
def find_latest_checkpoint(save_dir):
    checkpoint_files = glob.glob(os.path.join(save_dir, "checkpoint_epoch_*.pth"))
    if not checkpoint_files:
        return None
    return max(checkpoint_files, key=lambda x: int(x.split("_")[-1].split(".")[0]))


def load_checkpoint(model, optimizer, scheduler, checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    return checkpoint["epoch"] + 1


#########################################
# Training                              #
#########################################
def train_model(model, num_epochs=30, lr=1e-3, save_dir="./results"):
    os.makedirs(save_dir, exist_ok=True)

    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.1, patience=5
    )

    train_losses, val_losses = [], []
    train_metrics_history, val_metrics_history = [], []
    best_metrics = {
        "val_loss": float("inf"),
        "val_top1": 0.0,
        "val_top3": 0.0,
        "epoch": 0,
    }

    latest_checkpoint = find_latest_checkpoint(save_dir)
    start_epoch = 0
    if latest_checkpoint:
        print(f"Found checkpoint: {latest_checkpoint}")
        start_epoch = load_checkpoint(model, optimizer, scheduler, latest_checkpoint)
        print(f"Resuming training from epoch {start_epoch}")
        metrics_file = os.path.join(save_dir, "results.json")
        if os.path.exists(metrics_file):
            with open(metrics_file, "r") as f:
                results = json.load(f)
                train_losses = results.get("train_losses", [])
                val_losses = results.get("val_losses", [])
                train_metrics_history = results.get("train_metrics_history", [])
                val_metrics_history = results.get("val_metrics_history", [])
                if val_metrics_history:
                    best_epoch_idx = min(
                        range(len(val_metrics_history)),
                        key=lambda i: val_metrics_history[i].get(
                            "loss", float("inf")
                        ),
                    )
                    best_metrics = {
                        "val_loss": val_metrics_history[best_epoch_idx].get(
                            "loss", float("inf")
                        ),
                        "val_top1": val_metrics_history[best_epoch_idx].get(
                            "top1_accuracy", 0.0
                        ),
                        "val_top3": val_metrics_history[best_epoch_idx].get(
                            "top3_accuracy", 0.0
                        ),
                        "epoch": best_epoch_idx,
                    }
            print("Loaded metrics history from previous training")

    training_start_time = time.time()
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    for epoch in range(start_epoch, num_epochs):
        model.train()
        running_loss = 0.0
        train_y_true, train_y_pred, train_y_score = [], [], []
        epoch_start_time = time.time()

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device, non_blocking=True), labels.to(
                device, non_blocking=True
            )
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                outputs = model(inputs)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            train_y_true.extend(labels.detach().cpu().numpy())
            train_y_pred.extend(predicted.detach().cpu().numpy())
            train_y_score.extend(
                torch.softmax(outputs, dim=1).detach().cpu().numpy()
            )

        train_loss = running_loss / len(train_loader)
        train_losses.append(train_loss)
        train_metrics = calculate_metrics(
            train_y_true, train_y_pred, np.array(train_y_score)
        )
        train_metrics["loss"] = train_loss
        train_metrics_history.append(train_metrics)

        model.eval()
        running_loss = 0.0
        val_y_true, val_y_pred, val_y_score = [], [], []
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device, non_blocking=True), labels.to(
                    device, non_blocking=True
                )
                with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
                running_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                val_y_true.extend(labels.detach().cpu().numpy())
                val_y_pred.extend(predicted.detach().cpu().numpy())
                val_y_score.extend(
                    torch.softmax(outputs, dim=1).detach().cpu().numpy()
                )

        val_loss = running_loss / len(val_loader)
        val_losses.append(val_loss)
        val_metrics = calculate_metrics(
            val_y_true, val_y_pred, np.array(val_y_score)
        )
        val_metrics["loss"] = val_loss
        val_metrics_history.append(val_metrics)

        epoch_duration = time.time() - epoch_start_time
        print(f"\nEpoch {epoch + 1}/{num_epochs}:")
        print(f"  Train Loss: {train_loss:.4f}")
        print(f"  Train Top-1: {train_metrics['top1_accuracy']*100:.2f}%")
        print(f"  Train Top-3: {train_metrics['top3_accuracy']*100:.2f}%")
        print(f"  Val Loss: {val_loss:.4f}")
        print(f"  Val Top-1: {val_metrics['top1_accuracy']*100:.2f}%")
        print(f"  Val Top-3: {val_metrics['top3_accuracy']*100:.2f}%")
        print(f"  Epoch Time: {epoch_duration:.2f} seconds")

        scheduler.step(val_loss)

        if val_loss < best_metrics["val_loss"]:
            best_metrics["val_loss"] = val_loss
            best_metrics["val_top1"] = val_metrics["top1_accuracy"]
            best_metrics["val_top3"] = val_metrics["top3_accuracy"]
            best_metrics["epoch"] = len(val_metrics_history) - 1
            checkpoint_path = os.path.join(save_dir, "best_model_checkpoint.pth")
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "loss": val_loss,
                    "metrics": val_metrics,
                },
                checkpoint_path,
            )
            print(f"  New best model saved! (Val Loss: {val_loss:.4f})")

        if (epoch + 1) % 10 == 0:
            checkpoint_path = os.path.join(
                save_dir, f"checkpoint_epoch_{epoch + 1}.pth"
            )
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "loss": val_loss,
                    "metrics": val_metrics,
                },
                checkpoint_path,
            )
            print(f"  Regular checkpoint saved for epoch {epoch + 1}")

        results = {
            "train_losses": [m["loss"] for m in train_metrics_history],
            "val_losses": [m["loss"] for m in val_metrics_history],
            "train_metrics_history": train_metrics_history,
            "val_metrics_history": val_metrics_history,
            "best_validation": {
                "epoch": best_metrics["epoch"] + 1,
                "metrics": val_metrics_history[best_metrics["epoch"]]
                if best_metrics["epoch"] < len(val_metrics_history)
                else val_metrics_history[-1],
            },
        }
        with open(os.path.join(save_dir, "results.json"), "w") as f:
            json.dump(results, f, indent=4)

    print("\nBest Validation Results (Epoch {}):".format(best_metrics["epoch"] + 1))
    print(f"  Loss: {best_metrics['val_loss']:.4f}")
    print(f"  Top-1: {best_metrics['val_top1']*100:.2f}%")
    print(f"  Top-3: {best_metrics['val_top3']*100:.2f}%")

    total_training_time = time.time() - training_start_time
    training_time_formatted = str(timedelta(seconds=int(total_training_time)))
    print(f"\nTotal training time: {training_time_formatted}")

    model.eval()
    test_loss = 0.0
    test_y_true, test_y_pred, test_y_score = [], [], []
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device, non_blocking=True), labels.to(
                device, non_blocking=True
            )
            with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                outputs = model(inputs)
                loss = nn.CrossEntropyLoss()(outputs, labels)
            test_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            test_y_true.extend(labels.detach().cpu().numpy())
            test_y_pred.extend(predicted.detach().cpu().numpy())
            test_y_score.extend(
                torch.softmax(outputs, dim=1).detach().cpu().numpy()
            )

    test_loss /= len(test_loader)
    test_metrics = calculate_metrics(
        test_y_true, test_y_pred, np.array(test_y_score)
    )
    # Store loss inside test_metrics so it is available in results.json and text outputs
    test_metrics["loss"] = test_loss
    print("\nFinal Test Results:")
    print(f"  Loss: {test_loss:.4f}")
    print(f"  Top-1: {test_metrics['top1_accuracy']*100:.2f}%")
    print(f"  Top-3: {test_metrics['top3_accuracy']*100:.2f}%")

    train_class_report = classification_report(
        train_y_true, train_y_pred, target_names=class_names, zero_division=0
    )
    test_class_report = classification_report(
        test_y_true, test_y_pred, target_names=class_names, zero_division=0
    )

    print("\nClassification Report - Train:\n")
    print(train_class_report)
    print("\nClassification Report - Test:\n")
    print(test_class_report)

    train_report_path = os.path.join(save_dir, "train_classification_report.txt")
    test_report_path = os.path.join(save_dir, "test_classification_report.txt")
    with open(train_report_path, "w") as f:
        f.write(train_class_report)
    with open(test_report_path, "w") as f:
        f.write(test_class_report)

    os.makedirs(save_dir, exist_ok=True)
    plots_dir = os.path.join(save_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    import matplotlib

    matplotlib.use("Agg")

    conf_matrix = confusion_matrix(test_y_true, test_y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues")
    plt.title("Test Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.savefig(os.path.join(plots_dir, "test_confusion_matrix.png"))
    plt.close()

    train_conf_matrix = confusion_matrix(train_y_true, train_y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(train_conf_matrix, annot=True, fmt="d", cmap="Blues")
    plt.title("Training Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.savefig(os.path.join(plots_dir, "train_confusion_matrix.png"))
    plt.close()

    epochs = range(1, len(train_metrics_history) + 1)
    train_top1 = [m["top1_accuracy"] * 100 for m in train_metrics_history]
    train_top3 = [m["top3_accuracy"] * 100 for m in train_metrics_history]
    val_top1 = [m["top1_accuracy"] * 100 for m in val_metrics_history]
    val_top3 = [m["top3_accuracy"] * 100 for m in val_metrics_history]

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_top1, "b-", label="Train Top-1")
    plt.plot(epochs, train_top3, "b--", label="Train Top-3")
    plt.plot(epochs, val_top1, "r-", label="Val Top-1")
    plt.plot(epochs, val_top3, "r--", label="Val Top-3")
    plt.title("Top-1 and Top-3 Accuracies Comparison")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(plots_dir, "top1_top3_comparison.png"))
    plt.close()

    tr_losses = [epoch_data["loss"] for epoch_data in train_metrics_history]
    va_losses = [epoch_data["loss"] for epoch_data in val_metrics_history]
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, tr_losses, "b-", label="Train Loss")
    plt.plot(epochs, va_losses, "r-", label="Val Loss")
    plt.title("Training and Validation Losses")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(plots_dir, "loss_curves.png"))
    plt.close()

    model_stats = compute_model_statistics(
        model, input_size=(3, 224, 224), device=device
    )

    def convert_to_serializable(obj):
        if isinstance(obj, dict):
            return {k: convert_to_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_serializable(item) for item in list(obj)]
        elif isinstance(obj, (np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, (np.int32, np.int64)):
            return int(obj)
        elif obj is None:
            return None
        return obj

    with open(os.path.join(save_dir, "model_statistics.json"), "w") as f:
        json.dump(convert_to_serializable(model_stats), f, indent=4)

    # Best training epoch based on lowest training loss
    best_train_epoch_idx = min(
        range(len(train_metrics_history)),
        key=lambda i: train_metrics_history[i].get("loss", float("inf"))
    ) if train_metrics_history else 0

    # Final results.json including full histories and best_train
    results = {
        "train_losses": tr_losses,
        "val_losses": va_losses,
        "train_top1_accuracies": train_top1,
        "train_top3_accuracies": train_top3,
        "val_top1_accuracies": val_top1,
        "val_top3_accuracies": val_top3,
        "test_loss": test_loss,
        "test_metrics": convert_to_serializable(test_metrics),
        "best_train": {
            "epoch": best_train_epoch_idx + 1,
            "metrics": convert_to_serializable(
                train_metrics_history[best_train_epoch_idx]
                if train_metrics_history else {}
            ),
        },
        "best_validation": {
            "epoch": best_metrics["epoch"] + 1,
            "metrics": convert_to_serializable(
                val_metrics_history[best_metrics["epoch"]]
                if best_metrics["epoch"] < len(val_metrics_history)
                else val_metrics_history[-1]
            ),
        },
        "model_statistics": convert_to_serializable(model_stats),
        "train_metrics_history": convert_to_serializable(train_metrics_history),
        "val_metrics_history": convert_to_serializable(val_metrics_history),
    }
    with open(os.path.join(save_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=4)

    # Also save human-readable metrics like DenseNet121 / EfficientNetB0
    detailed_path = os.path.join(save_dir, "detailed_metrics.txt")

    def _fmt(v):
        if isinstance(v, (float, np.floating)):
            return f"{v:.3f}"
        return str(v) if v is not None else "N/A"

    with open(detailed_path, "w") as f:
        # TRAINING METRICS (Final Epoch)
        f.write("TRAINING METRICS (Final Epoch):\n")
        f.write("=============================\n")
        if train_metrics_history:
            final_train = train_metrics_history[-1]
            for metric, value in final_train.items():
                f.write(f"{metric}: {_fmt(value)}\n")
        f.write("\n")

        # VALIDATION METRICS (Best Epoch)
        f.write("VALIDATION METRICS (Best Epoch):\n")
        f.write("==============================\n")
        if val_metrics_history:
            best_val = val_metrics_history[best_metrics["epoch"]]
            for metric, value in best_val.items():
                f.write(f"{metric}: {_fmt(value)}\n")
        f.write("\n")

        # TEST METRICS
        f.write("TEST METRICS:\n")
        f.write("=============\n")
        for metric, value in test_metrics.items():
            f.write(f"{metric}: {_fmt(value)}\n")
        f.write("\n")

        # TRAINING TIME
        f.write("TRAINING TIME:\n")
        f.write("=============\n")
        f.write(f"Total training time: {training_time_formatted}\n")
        f.write(f"Average time per epoch: {total_training_time/len(train_metrics_history):.3f} seconds\n")

    # Save epoch-wise training/validation metrics (trained matrix)
    epoch_metrics_path = os.path.join(save_dir, "training_metrics.txt")
    with open(epoch_metrics_path, "w") as f:
        f.write("Epoch-wise Training and Validation Metrics:\n")
        for i, epoch_idx in enumerate(range(len(train_metrics_history))):
            actual_epoch = i
            f.write(f"Epoch {actual_epoch+1}:\n")
            f.write(f"  Train Loss: {train_metrics_history[epoch_idx]['loss']:.3f}\n")
            f.write(f"  Train Top-1: {train_metrics_history[epoch_idx]['top1_accuracy']*100:.3f}%\n")
            f.write(f"  Train Top-3: {train_metrics_history[epoch_idx]['top3_accuracy']*100:.3f}%\n")
            f.write(f"  Val Loss: {val_metrics_history[epoch_idx]['loss']:.3f}\n")
            f.write(f"  Val Top-1: {val_metrics_history[epoch_idx]['top1_accuracy']*100:.3f}%\n")
            f.write(f"  Val Top-3: {val_metrics_history[epoch_idx]['top3_accuracy']*100:.3f}%\n")
            f.write("\n")
        f.write(f"Final Test Loss: {test_loss:.3f}\n")
        f.write(f"Test Top-1: {test_metrics['top1_accuracy']*100:.3f}%\n")
        f.write(f"Test Top-3: {test_metrics['top3_accuracy']*100:.3f}%\n")
        f.write(f"Total training time: {training_time_formatted}\n")

    model_save_path = os.path.join(save_dir, "trained_model_efficientnet_b1.pth")
    torch.save(model.state_dict(), model_save_path)
    print(f"Trained model saved to {model_save_path}")
    print(f"All outputs have been saved to {os.path.abspath(save_dir)}")

    metrics_history = {
        "train": train_metrics_history,
        "val": val_metrics_history,
        "test": test_metrics,
        "best_validation": {
            "epoch": best_metrics["epoch"],
            "metrics": val_metrics_history[best_metrics["epoch"]],
        },
    }
    return model, metrics_history


#########################################
# Results directory setup               #
#########################################
from datetime import datetime as dt

_timestamp = dt.now().strftime("%Y%m%d_%H%M%S")

_base_results_dir = r"C:\Users\dines\Downloads\VGG16\VGG16\EfficientnetB1\resultefficientnetB1"

if os.path.exists(_base_results_dir):
    if not os.path.isdir(_base_results_dir):
        _backup_dir = os.path.join(
            os.path.dirname(_base_results_dir), "result_efficientnet_b1_file_backup"
        )
        os.makedirs(_backup_dir, exist_ok=True)
        _fname = os.path.basename(_base_results_dir)
        _backup_name = f"{_fname}_backup_{_timestamp}"
        _backup_path = os.path.join(_backup_dir, _backup_name)
        shutil.move(_base_results_dir, _backup_path)
        print(
            f"Moved existing file '{_base_results_dir}' to backup '{_backup_path}'"
        )
else:
    os.makedirs(_base_results_dir, exist_ok=True)

results_dir = os.path.join(
    _base_results_dir, f"efficientnet_b1_training_{_timestamp}"
)
os.makedirs(results_dir, exist_ok=True)
os.makedirs(os.path.join(results_dir, "checkpoints"), exist_ok=True)
os.makedirs(os.path.join(results_dir, "plots"), exist_ok=True)
os.makedirs(os.path.join(results_dir, "models"), exist_ok=True)

print(f"All outputs will be saved to: {os.path.abspath(results_dir)}")


#########################################
# Instantiate and train                 #
#########################################
if __name__ == "__main__":
    model_to_train = get_efficientnet_b1_model(num_classes=num_classes, dropout=0.5)
    trained_model, metrics_history = train_model(
        model_to_train,
        save_dir=r"C:\Users\dines\Downloads\VGG16\VGG16\EfficientnetB1\resultefficientnetB1",
        num_epochs=10,
        lr=3e-4,
    )

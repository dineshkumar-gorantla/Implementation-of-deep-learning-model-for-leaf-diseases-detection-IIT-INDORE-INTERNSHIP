import os
import json
import time
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
import torchvision.transforms as T
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, 
    precision_score, 
    recall_score, 
    f1_score, 
    roc_auc_score,
    classification_report,
    confusion_matrix
)
from contextlib import nullcontext  # for handling device-specific context
import datetime
import glob 

##############################
# 1. CNN MODELS (Pure CNNs)  #
##############################
def get_densenet121_model(num_classes=1000, pretrained=False):
    model = models.densenet121(pretrained=pretrained)
    model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    return model
#############################################
# Helper: Compute Model Statistics Function #
#############################################

def compute_model_statistics(model, input_size=(3, 224, 224), device="cpu"):
    """
    Compute FLOPs, total parameters, estimated memory usage, and average inference time.
    Requires the 'ptflops' package.
    """
    try:
        from ptflops import get_model_complexity_info
        with torch.cuda.device(0) if device == "cuda" else nullcontext():
            flops, ptflops_params = get_model_complexity_info(
                model, input_size, as_strings=True,
                print_per_layer_stat=False, verbose=False
            )
    except ImportError:
        flops, ptflops_params = "N/A", "N/A"
        print("ptflops package not found. Skipping FLOPs calculation.")

    total_params = sum(p.numel() for p in model.parameters())
    estimated_memory_usage_bytes = total_params * 4  # assuming float32 (4 bytes per parameter)

    dummy_input = torch.randn(1, *input_size).to(device)
    model.eval()
    # Warm-up
    with torch.no_grad():
        for _ in range(10):
            _ = model(dummy_input)
    # Measure inference time over 100 runs.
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
        "avg_inference_time_seconds": avg_inference_time
    }
    return stats

#########################################
# Define Data Transforms and DataLoaders #
#########################################

# Common transform for most models; note that InceptionV3 might need a 299x299 resize.
transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

# Adjust these paths to your dataset directories (assumes train, val, test folders)
train_dir = r"C:\Users\dines\Downloads\VGG16\VGG16\dataset_split\train"
val_dir   = r"C:\Users\dines\Downloads\VGG16\VGG16\dataset_split\val"
test_dir  = r"C:\Users\dines\Downloads\VGG16\VGG16\dataset_split\test"

train_set = ImageFolder(root=train_dir, transform=transform)
val_set = ImageFolder(root=val_dir, transform=transform)
test_set = ImageFolder(root=test_dir, transform=transform)

# Dynamically determine the number of classes from the training folder.
num_classes = len(train_set.classes)
print(f"Number of classes detected: {num_classes}")
print(f"Classes: {train_set.classes}")

train_loader = DataLoader(train_set, batch_size=32, shuffle=True)
val_loader   = DataLoader(val_set, batch_size=32, shuffle=False)
test_loader  = DataLoader(test_set, batch_size=32, shuffle=False)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#########################################
# Enhanced Metrics Calculation Function #
#########################################

def calculate_metrics(y_true, y_pred, y_score=None):
    """
    Calculate comprehensive metrics including accuracy, precision, recall, F1-score, and AUC
    in micro, macro, and weighted forms. Also includes top1 and top3 accuracy.
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        y_score: Probability scores for each class (for AUC calculation)
        
    Returns:
        Dictionary containing all metrics
    """
    metrics = {}
    
    # Basic accuracy (top1)
    metrics['accuracy'] = accuracy_score(y_true, y_pred)
    metrics['top1_accuracy'] = metrics['accuracy']  # Same as regular accuracy
    
    # Top3 accuracy (if y_score is provided)
    if y_score is not None and y_score.shape[1] >= 3:  # Make sure we have at least 3 classes
        top3_correct = 0
        for i, true_label in enumerate(y_true):
            # Get indices of top 3 predictions (sorted by probability in descending order)
            top3_indices = np.argsort(y_score[i])[::-1][:3]  # Reverse sort and take first 3
            if true_label in top3_indices:
                top3_correct += 1
        metrics['top3_accuracy'] = top3_correct / len(y_true)
    else:
        # If we have fewer than 3 classes, top3 accuracy doesn't make sense
        if y_score is not None and y_score.shape[1] < 3:
            print("Warning: Fewer than 3 classes, top3 accuracy will be the same as top1")
            metrics['top3_accuracy'] = metrics['accuracy']
        else:
            metrics['top3_accuracy'] = None
    
    # Precision
    metrics['precision_micro'] = precision_score(y_true, y_pred, average='micro', zero_division=0)
    metrics['precision_macro'] = precision_score(y_true, y_pred, average='macro', zero_division=0)
    metrics['precision_weighted'] = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    
    # Recall
    metrics['recall_micro'] = recall_score(y_true, y_pred, average='micro', zero_division=0)
    metrics['recall_macro'] = recall_score(y_true, y_pred, average='macro', zero_division=0)
    metrics['recall_weighted'] = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    
    # F1 Score
    metrics['f1_micro'] = f1_score(y_true, y_pred, average='micro', zero_division=0)
    metrics['f1_macro'] = f1_score(y_true, y_pred, average='macro', zero_division=0)
    metrics['f1_weighted'] = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    
    # AUC (if probability scores are provided)
    if y_score is not None:
        try:
            # One-hot encode the true labels for multi-class ROC AUC
            y_true_onehot = np.zeros((len(y_true), len(np.unique(y_true))))
            for i, val in enumerate(y_true):
                y_true_onehot[i, val] = 1
                
            metrics['auc_micro'] = roc_auc_score(y_true_onehot, y_score, average='micro', multi_class='ovr')
            metrics['auc_macro'] = roc_auc_score(y_true_onehot, y_score, average='macro', multi_class='ovr')
            metrics['auc_weighted'] = roc_auc_score(y_true_onehot, y_score, average='weighted', multi_class='ovr')
        except Exception as e:
            print(f"Warning: Could not calculate AUC metrics: {e}")
            metrics['auc_micro'] = metrics['auc_macro'] = metrics['auc_weighted'] = None
    
    return metrics

#########################################
# Enhanced Training Function #
#########################################
def find_latest_checkpoint(save_dir):
    """Find the latest checkpoint file in the save directory."""
    checkpoint_files = glob.glob(os.path.join(save_dir, "checkpoint_epoch_*.pth"))
    if not checkpoint_files:
        return None
    return max(checkpoint_files, key=lambda x: int(x.split('_')[-1].split('.')[0]))

def load_checkpoint(model, optimizer, scheduler, checkpoint_path):
    """Load checkpoint and return the starting epoch."""
    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    return checkpoint['epoch'] + 1  # Return next epoch to start from


def train_model(model, num_epochs=10, lr=0.0001, save_dir="./results"):
    # Create output directory if it doesn't exist.
    os.makedirs(save_dir, exist_ok=True)

    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    
    # Add learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=3)

    # Initialize metric tracking
    train_losses, val_losses = [], []
    train_metrics_history = []  # Store all training metrics for each epoch
    val_metrics_history = []    # Store all validation metrics for each epoch
    best_metrics = {
        'val_loss': float('inf'),
        'val_top1': 0.0,
        'val_top3': 0.0,
        'epoch': 0
    }
    
    # Try to load the latest checkpoint
    latest_checkpoint = find_latest_checkpoint(save_dir)
    start_epoch = 0
    
    if latest_checkpoint:
        print(f"Found checkpoint: {latest_checkpoint}")
        start_epoch = load_checkpoint(model, optimizer, scheduler, latest_checkpoint)
        print(f"Resuming training from epoch {start_epoch}")
        
        # Load metrics history if available
        metrics_file = os.path.join(save_dir, "results.json")
        if os.path.exists(metrics_file):
            with open(metrics_file, 'r') as f:
                results = json.load(f)
                train_losses = results.get("train_losses", [])
                val_losses = results.get("val_losses", [])
                train_metrics_history = results.get("train_metrics_history", [])
                val_metrics_history = results.get("val_metrics_history", [])
                
                # Load best metrics from history
                if val_metrics_history:
                    best_epoch_idx = min(range(len(val_metrics_history)), 
                                       key=lambda i: val_metrics_history[i].get("loss", float('inf')))
                    best_metrics = {
                        'val_loss': val_metrics_history[best_epoch_idx].get("loss", float('inf')),
                        'val_top1': val_metrics_history[best_epoch_idx].get("top1_accuracy", 0.0),
                        'val_top3': val_metrics_history[best_epoch_idx].get("top3_accuracy", 0.0),
                        'epoch': best_epoch_idx
                    }
                print(f"Loaded metrics history from previous training")
    
    # Initialize timer for training duration
    training_start_time = time.time()

    for epoch in range(start_epoch, num_epochs):
        model.train()
        running_loss = 0.0
        train_y_true, train_y_pred, train_y_score = [], [], []

        # Start epoch timer
        epoch_start_time = time.time()

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            
            # Collect for metrics calculation
            train_y_true.extend(labels.cpu().numpy())
            train_y_pred.extend(predicted.cpu().numpy())
            train_y_score.extend(torch.softmax(outputs, dim=1).detach().cpu().numpy())

        train_loss = running_loss / len(train_loader)
        train_losses.append(train_loss)

        # Calculate training metrics
        train_metrics = calculate_metrics(train_y_true, train_y_pred, np.array(train_y_score))
        train_metrics['loss'] = train_loss  # Add loss to the metrics dictionary
        train_metrics_history.append(train_metrics)
        
        # Validation phase
        model.eval()
        running_loss = 0.0
        val_y_true, val_y_pred, val_y_score = [], [], []
        
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                running_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                
                # Collect for metrics calculation
                val_y_true.extend(labels.cpu().numpy())
                val_y_pred.extend(predicted.cpu().numpy())
                val_y_score.extend(torch.softmax(outputs, dim=1).detach().cpu().numpy())
                
        val_loss = running_loss / len(val_loader)
        val_losses.append(val_loss)
        
        # Calculate validation metrics
        val_metrics = calculate_metrics(val_y_true, val_y_pred, np.array(val_y_score))
        val_metrics['loss'] = val_loss  # Add loss to the metrics dictionary
        val_metrics_history.append(val_metrics)
        
        # Calculate epoch duration
        epoch_duration = time.time() - epoch_start_time
        
        # Print epoch results
        print(f"\nEpoch {epoch+1}/{num_epochs}:")
        print(f"  Train Loss: {train_loss:.4f}")
        print(f"  Train Top-1: {train_metrics['top1_accuracy']*100:.2f}%")
        print(f"  Train Top-3: {train_metrics['top3_accuracy']*100:.2f}%")
        print(f"  Val Loss: {val_loss:.4f}")
        print(f"  Val Top-1: {val_metrics['top1_accuracy']*100:.2f}%")
        print(f"  Val Top-3: {val_metrics['top3_accuracy']*100:.2f}%")
        print(f"  Epoch Time: {epoch_duration:.2f} seconds")
        
        # Update learning rate scheduler
        scheduler.step(val_loss)
        
        # Update best metrics and save checkpoints
        if val_loss < best_metrics['val_loss']:
            best_metrics['val_loss'] = val_loss
            best_metrics['val_top1'] = val_metrics['top1_accuracy']
            best_metrics['val_top3'] = val_metrics['top3_accuracy']
            best_metrics['epoch'] = len(val_metrics_history) - 1
            
            checkpoint_path = os.path.join(save_dir, "best_model_checkpoint.pth")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'loss': val_loss,
                'metrics': val_metrics,
            }, checkpoint_path)
            print(f"  New best model saved! (Val Loss: {val_loss:.4f})")
        

        if (epoch + 1) % 2 == 0:
            checkpoint_path = os.path.join(save_dir, f"checkpoint_epoch_{epoch+1}.pth")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'loss': val_loss,
                'metrics': val_metrics,
            }, checkpoint_path)
            print(f"  Regular checkpoint saved for epoch {epoch+1}")
            
        # Save intermediate results after each epoch
        results = {
            "train_losses": [m['loss'] for m in train_metrics_history],
            "val_losses": [m['loss'] for m in val_metrics_history],
            "train_metrics_history": train_metrics_history,
            "val_metrics_history": val_metrics_history,
            "best_validation": {
                "epoch": best_metrics['epoch'] + 1,
                "metrics": val_metrics_history[best_metrics['epoch']] if best_metrics['epoch'] < len(val_metrics_history) else val_metrics_history[-1]
            }
        }
        results_path = os.path.join(save_dir, "results.json")
        with open(results_path, "w") as f:
            json.dump(results, f, indent=4)

    # Print best validation results
    print("\nBest Validation Results (Epoch {}):"
          .format(best_metrics['epoch'] + 1))
    print(f"  Loss: {best_metrics['val_loss']:.4f}")
    print(f"  Top-1: {best_metrics['val_top1']*100:.2f}%")
    print(f"  Top-3: {best_metrics['val_top3']*100:.2f}%")

    # Calculate total training time
    total_training_time = time.time() - training_start_time
    training_time_formatted = str(datetime.timedelta(seconds=int(total_training_time)))
    print(f"\nTotal training time: {training_time_formatted}")

    # Test evaluation
    model.eval()
    test_loss = 0.0
    test_y_true, test_y_pred, test_y_score = [], [], []
    
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            test_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            
            test_y_true.extend(labels.cpu().numpy())
            test_y_pred.extend(predicted.cpu().numpy())
            test_y_score.extend(torch.softmax(outputs, dim=1).detach().cpu().numpy())
            
    test_loss /= len(test_loader)
    test_metrics = calculate_metrics(test_y_true, test_y_pred, np.array(test_y_score))
    
    # Print final test results
    print("\nFinal Test Results:")
    print(f"  Loss: {test_loss:.4f}")
    print(f"  Top-1: {test_metrics['top1_accuracy']*100:.2f}%")
    print(f"  Top-3: {test_metrics['top3_accuracy']*100:.2f}%")

    # Save all metrics history
    metrics_history = {
        'train': train_metrics_history,
        'val': val_metrics_history,
        'test': test_metrics,
        'best_validation': {
            'epoch': best_metrics['epoch'],
            'metrics': val_metrics_history[best_metrics['epoch']]
        }
    }
    
    # Plot comparison of top-1 and top-3 accuracies
    plt.figure(figsize=(10, 6))
    # Use the actual length of history instead of num_epochs
    actual_epochs = len(train_metrics_history)
    epochs = range(1, actual_epochs + 1)
    train_top1 = [m['top1_accuracy'] * 100 for m in train_metrics_history]
    train_top3 = [m['top3_accuracy'] * 100 for m in train_metrics_history]
    val_top1 = [m['top1_accuracy'] * 100 for m in val_metrics_history]
    val_top3 = [m['top3_accuracy'] * 100 for m in val_metrics_history]
    plt.plot(epochs, train_top1, 'b-', label='Train Top-1')
    plt.plot(epochs, train_top3, 'b--', label='Train Top-3')
    plt.plot(epochs, val_top1, 'r-', label='Val Top-1')
    plt.plot(epochs, val_top3, 'r--', label='Val Top-3')
    plt.title('Top-1 and Top-3 Accuracies Comparison')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, 'top1_top3_comparison.png'))
    plt.close()

    # Plot loss curves
    plt.figure(figsize=(10, 6))
    # Use actual epochs for x-axis to match the metrics array dimensions
    train_losses = [epoch_data['loss'] for epoch_data in train_metrics_history]
    val_losses = [epoch_data['loss'] for epoch_data in val_metrics_history]
    plt.plot(epochs, train_losses, 'b-', label='Train Loss')
    plt.plot(epochs, val_losses, 'r-', label='Val Loss')
    plt.title('Training and Validation Losses')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, 'loss_curves.png'))
    plt.close()

    # Confusion Matrix Plot for Test Data
    conf_matrix = confusion_matrix(test_y_true, test_y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues')
    plt.title("Test Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    conf_matrix_path = os.path.join(save_dir, "test_confusion_matrix.png")
    plt.savefig(conf_matrix_path)
    plt.close()
    
    # Confusion Matrix Plot for Training Data
    # Use the last epoch's training data for the confusion matrix
    train_conf_matrix = confusion_matrix(train_y_true, train_y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(train_conf_matrix, annot=True, fmt='d', cmap='Blues')
    plt.title("Training Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    train_conf_matrix_path = os.path.join(save_dir, "train_confusion_matrix.png")
    plt.savefig(train_conf_matrix_path)
    plt.close()
    
    # Save classification reports
    train_y_true_all = []
    train_y_pred_all = []
    for epoch in range(num_epochs):
        train_y_true_all.extend(train_metrics_history[epoch].get('y_true', []))
        train_y_pred_all.extend(train_metrics_history[epoch].get('y_pred', []))
    
    # If we don't have the raw predictions stored in metrics history, use the last epoch's data
    if not train_y_true_all:
        train_cls_report = classification_report(train_y_true, train_y_pred)
    else:
        train_cls_report = classification_report(train_y_true_all, train_y_pred_all)
    
    test_cls_report = classification_report(test_y_true, test_y_pred)
    
    train_report_path = os.path.join(save_dir, "train_classification_report.txt")
    with open(train_report_path, "w") as f:
        f.write(train_cls_report)
    
    test_report_path = os.path.join(save_dir, "test_classification_report.txt")
    with open(test_report_path, "w") as f:
        f.write(test_cls_report)

    # Save detailed metrics
    metrics_path = os.path.join(save_dir, "detailed_metrics.txt")
    with open(metrics_path, "w") as f:
        f.write("TRAINING METRICS (Final Epoch):\n")
        f.write("=============================\n")
        for metric, value in train_metrics_history[-1].items():
            if value is not None:
                f.write(f"{metric}: {value:.4f}\n")
            else:
                f.write(f"{metric}: N/A\n")
        
        f.write("\nVALIDATION METRICS (Best Epoch):\n")
        f.write("==============================\n")
        best_val_metrics = val_metrics_history[best_metrics['epoch']]
        for metric, value in best_val_metrics.items():
            if value is not None:
                f.write(f"{metric}: {value:.4f}\n")
            else:
                f.write(f"{metric}: N/A\n")
        
        f.write("\nTEST METRICS:\n")
        f.write("=============\n")
        for metric, value in test_metrics.items():
            if value is not None:
                f.write(f"{metric}: {value:.4f}\n")
            else:
                f.write(f"{metric}: N/A\n")
        
        # Add training time information
        f.write("\nTRAINING TIME:\n")
        f.write("=============\n")
        f.write(f"Total training time: {training_time_formatted}\n")
        f.write(f"Average time per epoch: {total_training_time/num_epochs:.2f} seconds\n")
    
    # Save epoch-wise metrics
    epoch_metrics_path = os.path.join(save_dir, "training_metrics.txt")
    with open(epoch_metrics_path, "w") as f:
        f.write("Epoch-wise Training and Validation Metrics:\n")
        # Use the actual history length rather than num_epochs
        for i, epoch_idx in enumerate(range(len(train_metrics_history))):
            actual_epoch = start_epoch + i  # Calculate the true epoch number
            f.write(f"Epoch {actual_epoch+1}:\n")
            f.write(f"  Train Loss: {train_metrics_history[epoch_idx]['loss']:.4f}\n")
            f.write(f"  Train Top-1: {train_metrics_history[epoch_idx]['top1_accuracy']*100:.2f}%\n")
            f.write(f"  Train Top-3: {train_metrics_history[epoch_idx]['top3_accuracy']*100:.2f}%\n")
            f.write(f"  Val Loss: {val_metrics_history[epoch_idx]['loss']:.4f}\n")
            f.write(f"  Val Top-1: {val_metrics_history[epoch_idx]['top1_accuracy']*100:.2f}%\n")
            f.write(f"  Val Top-3: {val_metrics_history[epoch_idx]['top3_accuracy']*100:.2f}%\n")
            f.write("\n")
        f.write(f"Final Test Loss: {test_loss:.4f}\n")
        f.write(f"Test Top-1: {test_metrics['top1_accuracy']*100:.2f}%\n")
        f.write(f"Test Top-3: {test_metrics['top3_accuracy']*100:.2f}%\n")
        f.write(f"Total training time: {training_time_formatted}\n")
    
    # Compute and save model statistics
    model_stats = compute_model_statistics(model, input_size=(3, 224, 224), device=device)
    stats_path = os.path.join(save_dir, "model_statistics.json")
    with open(stats_path, "w") as f:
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
        
        json.dump(convert_to_serializable(model_stats), f, indent=4)

    # Compile all results in a dictionary and save to JSON
    results = {
        "train_losses": [m['loss'] for m in train_metrics_history],
        "val_losses": [m['loss'] for m in val_metrics_history],
        "train_top1_accuracies": train_top1,
        "train_top3_accuracies": train_top3,
        "val_top1_accuracies": val_top1,
        "val_top3_accuracies": val_top3,
        "test_loss": test_loss,
        "test_metrics": convert_to_serializable(test_metrics),
        "best_validation": {
            "epoch": best_metrics['epoch'] + 1,
            "metrics": convert_to_serializable(val_metrics_history[best_metrics['epoch']] if best_metrics['epoch'] < len(val_metrics_history) else val_metrics_history[-1])
        },
        "model_statistics": convert_to_serializable(model_stats),
        "training_time": {
            "total_seconds": total_training_time,
            "formatted": training_time_formatted,
            "average_epoch_seconds": total_training_time/num_epochs
        },
        "plots": {
            "top1_top3_comparison": os.path.join(save_dir, 'top1_top3_comparison.png'),
            "loss_curves": os.path.join(save_dir, 'loss_curves.png'),
            "test_confusion_matrix": conf_matrix_path,
            "train_confusion_matrix": train_conf_matrix_path
        }
    }
    results_path = os.path.join(save_dir, "results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=4)

    # Save the trained model
    model_save_path = os.path.join(save_dir, "trained_model.pth")
    torch.save(model.state_dict(), model_save_path)
    print(f"Trained model saved to {model_save_path}")
    print(f"All outputs have been saved to {os.path.abspath(save_dir)}")

    return model, metrics_history

# Instantiate DenseNet121 from scratch (no pretrained weights)
model_to_train = get_densenet121_model(num_classes=num_classes, pretrained=False)

# Change the number of epochs, learning rate, and output directory as needed.
trained_model, metrics_history = train_model(
    model_to_train,
    num_epochs=6,
    lr=0.001,
    save_dir=r"C:\Users\dines\Downloads\VGG16\VGG16\Densenet256\resultdensenet256\densenet256_training_20251215_115610"
)


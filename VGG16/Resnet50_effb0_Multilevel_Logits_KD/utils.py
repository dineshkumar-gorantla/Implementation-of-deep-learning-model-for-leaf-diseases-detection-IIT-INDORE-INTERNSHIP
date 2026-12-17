"""
Contains various utility functions for PyTorch model used during training and testing.
"""

import os
import json
import time
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Union, Dict, List, Tuple
from contextlib import nullcontext
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score


def save_model(model: torch.nn.Module,
               target_dir: Union[str, Path],
               model_name: str) -> None:
    """Saves a PyTorch model to a target directory.

    Args:
        model: A target PyTorch model to save.
        target_dir: A directory for saving the model to (str or Path).
        model_name: A filename for the saved model. Should include
            either ".pth" or ".pt" as the file extension.

    Example usage:
        save_model(model=model_0,
                   target_dir="models",
                   model_name="05_going_modular_tingvgg_model.pth")
    """

    # Convert target_dir to Path if it isn't already
    target_dir_path = Path(target_dir)
    target_dir_path.mkdir(parents=True, exist_ok=True)

    # Create model save path
    assert model_name.endswith(".pth") or model_name.endswith(".pt"), \
        "model_name should end with '.pt' or '.pth'"
    model_save_path = target_dir_path / model_name

    # Save the model state_dict()
    print(f"[INFO] Saving model to: {model_save_path}")
    torch.save(obj=model.state_dict(), f=model_save_path)


def save_best_model(model: torch.nn.Module,
                    target_dir: Union[str, Path],
                    model_name: str) -> None:
    """Saves a PyTorch model to a target directory (without status message).

    Args:
        model: A target PyTorch model to save.
        target_dir: A directory for saving the model to (str or Path).
        model_name: A filename for the saved model. Should include
            either ".pth" or ".pt" as the file extension.
    """

    # Convert target_dir to Path if it isn't already
    target_dir_path = Path(target_dir)
    target_dir_path.mkdir(parents=True, exist_ok=True)

    # Create model save path
    assert model_name.endswith(".pth") or model_name.endswith(".pt"), \
        "model_name should end with '.pt' or '.pth'"
    model_save_path = target_dir_path / model_name

    # Save the model state_dict()
    torch.save(obj=model.state_dict(), f=model_save_path)


def calculate_topk_accuracy(output: torch.Tensor,
                           target: torch.Tensor,
                           topk: Tuple[int, ...] = (1, 3)) -> List[torch.Tensor]:
    """Calculates top-k accuracy for given k values.

    Args:
        output: Model predictions (logits)
        target: Ground truth labels
        topk: Tuple of k values for which to compute accuracy

    Returns:
        List of top-k accuracies for each k in topk
    """

    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        # Get the top k predictions
        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()  # Transpose to shape [k, batch_size]

        # Check if the target is in the top k predictions
        # Expand target to same shape as pred for comparison
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            # Count number of correct predictions in top-k
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            # Calculate accuracy as percentage
            res.append(correct_k.mul_(100.0 / batch_size))

        return res


def calculate_comprehensive_metrics(y_true: np.ndarray,
                                   y_pred: np.ndarray,
                                   y_pred_proba: np.ndarray,
                                   num_classes: int) -> Dict[str, float]:
    """Calculate comprehensive classification metrics.

    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        y_pred_proba: Predicted probabilities for each class
        num_classes: Number of classes

    Returns:
        Dictionary of metrics
    """

    # Convert tensors to numpy arrays if needed
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.cpu().numpy()
    if isinstance(y_pred_proba, torch.Tensor):
        y_pred_proba = y_pred_proba.cpu().numpy()

    # Calculate precision, recall, f1 with different averaging methods
    precision_micro, recall_micro, f1_micro, _ = precision_recall_fscore_support(
        y_true, y_pred, average='micro', zero_division=0
    )

    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average='macro', zero_division=0
    )

    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, average='weighted', zero_division=0
    )

    # Calculate AUC metrics if we have probability scores
    auc_metrics = {}

    if y_pred_proba is not None and y_pred_proba.shape[1] > 1:
        # One-hot encode the true labels for multi-class AUC calculation
        y_true_onehot = np.zeros((len(y_true), num_classes))
        for i, val in enumerate(y_true):
            y_true_onehot[i, val] = 1

        try:
            auc_micro = roc_auc_score(y_true_onehot, y_pred_proba, average='micro')
            auc_macro = roc_auc_score(y_true_onehot, y_pred_proba, average='macro')
            auc_weighted = roc_auc_score(y_true_onehot, y_pred_proba, average='weighted')
            auc_metrics = {
                'auc_micro': auc_micro,
                'auc_macro': auc_macro,
                'auc_weighted': auc_weighted
            }
        except Exception:
            # Fallback if AUC calculation fails
            auc_metrics = {
                'auc_micro': 0.0,
                'auc_macro': 0.0,
                'auc_weighted': 0.0
            }

    # Combine all metrics
    metrics = {
        'precision_micro': precision_micro,
        'precision_macro': precision_macro,
        'precision_weighted': precision_weighted,
        'recall_micro': recall_micro,
        'recall_macro': recall_macro,
        'recall_weighted': recall_weighted,
        'f1_micro': f1_micro,
        'f1_macro': f1_macro,
        'f1_weighted': f1_weighted,
        **auc_metrics
    }

    return metrics


def format_time(seconds: float) -> str:
    """Convert seconds to HH:MM:SS format.

    Args:
        seconds: Time in seconds

    Returns:
        Formatted time string in HH:MM:SS format
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def plot_training_curves(train_losses: List[float],
                        val_losses: List[float],
                        train_accuracies: List[float],
                        val_accuracies: List[float],
                        save_dir: str = "plots") -> Tuple[str, str]:
    """Plots and saves loss and accuracy curves over epochs.

    Generates line plots for training vs. validation loss and accuracy.

    Args:
        train_losses: List of training losses per epoch.
        val_losses: List of validation losses per epoch.
        train_accuracies: List of training accuracies per epoch.
        val_accuracies: List of validation accuracies per epoch.
        save_dir: Directory in which to save plot images.

    Returns:
        Tuple of file paths (loss_curve_path, accuracy_curve_path).
    """

    # Ensure output directory exists
    os.makedirs(save_dir, exist_ok=True)

    # Plot loss curves
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label="Train Loss", color='blue')
    plt.plot(val_losses, label="Validation Loss", color='red')
    plt.title("Loss Curves")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    loss_curve_path = os.path.join(save_dir, "loss_curve.png")
    plt.savefig(loss_curve_path, dpi=300, bbox_inches='tight')
    plt.close()

    # Plot accuracy curves
    plt.figure(figsize=(10, 6))
    plt.plot(train_accuracies, label="Train Accuracy", color='blue')
    plt.plot(val_accuracies, label="Validation Accuracy", color='red')
    plt.title("Accuracy Curves")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)
    acc_curve_path = os.path.join(save_dir, "accuracy_curve.png")
    plt.savefig(acc_curve_path, dpi=300, bbox_inches='tight')
    plt.close()

    # Return paths to saved plot images
    return loss_curve_path, acc_curve_path


def plot_top1_top3_comparison(train_top1_accuracies: List[float],
                             val_top1_accuracies: List[float],
                             train_top3_accuracies: List[float],
                             val_top3_accuracies: List[float],
                             save_dir: str = "plots") -> str:
    """Plot Top-1 and Top-3 accuracy comparison.

    Args:
        train_top1_accuracies: List of training Top-1 accuracies per epoch.
        val_top1_accuracies: List of validation Top-1 accuracies per epoch.
        train_top3_accuracies: List of training Top-3 accuracies per epoch.
        val_top3_accuracies: List of validation Top-3 accuracies per epoch.
        save_dir: Directory in which to save plot image.

    Returns:
        Path to the saved plot image.
    """

    # Ensure output directory exists
    os.makedirs(save_dir, exist_ok=True)

    plt.figure(figsize=(12, 8))
    epochs = range(len(train_top1_accuracies))

    # Plot lines with appropriate styles
    plt.plot(epochs, train_top1_accuracies, 'b-', label='Train Top-1', linewidth=2)
    plt.plot(epochs, val_top1_accuracies, 'r-', label='Val Top-1', linewidth=2)
    plt.plot(epochs, train_top3_accuracies, 'b--', label='Train Top-3', linewidth=2)
    plt.plot(epochs, val_top3_accuracies, 'r--', label='Val Top-3', linewidth=2)

    # Add title, labels, legend, grid
    plt.title('Top-1 and Top-3 Accuracies', fontsize=16)
    plt.xlabel('Epoch', fontsize=14)
    plt.ylabel('Accuracy (%)', fontsize=14)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.ylim(0, 100)

    # Save plot
    plot_path = os.path.join(save_dir, "top1_top3_comparison.png")
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()

    return plot_path


def generate_confusion_matrix(model: torch.nn.Module,
                             dataloader,
                             class_names: List[str],
                             device,
                             name: str,
                             save_dir: str = "plots") -> Tuple[str, np.ndarray, np.ndarray]:
    """Generates and saves a confusion matrix heatmap.

    Computes true vs. predicted labels and visualizes them in a heatmap.

    Args:
        model: A PyTorch model to evaluate on the dataset.
        dataloader: DataLoader for the dataset to compute the matrix.
        class_names: List of class names for axis labels.
        device: Computation device.
        name: Name for the output file.
        save_dir: Directory to save the heatmap image.

    Returns:
        Tuple (conf_matrix_path, all_targets, all_predictions).
    """

    # Set model to evaluation mode
    model.eval()

    # Initialize lists for labels
    all_preds, all_targets = [], []

    # Disable gradient calculations for efficiency
    with torch.inference_mode():
        # Loop through DataLoader batches
        for batch, (X, y) in enumerate(dataloader):
            X, y = X.to(device), y.to(device)

            # Forward pass
            logits = model(X)
            preds = torch.argmax(logits, dim=1)

            # Store predictions and targets
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(y.cpu().numpy())

    # Convert to numpy arrays
    all_targets = np.array(all_targets)
    all_preds = np.array(all_preds)

    # Create confusion matrix
    conf_matrix = confusion_matrix(all_targets, all_preds)

    # Plot and save confusion matrix
    os.makedirs(save_dir, exist_ok=True)

    plt.figure(figsize=(12, 10))
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')

    conf_matrix_path = os.path.join(save_dir, f"confusion_matrix_{name}.png")
    plt.savefig(conf_matrix_path, dpi=300, bbox_inches='tight')
    plt.close()

    return conf_matrix_path, all_targets, all_preds


def generate_classification_report(y_true: np.ndarray,
                                  y_pred: np.ndarray,
                                  class_names: List[str],
                                  name: str,
                                  save_dir: str = "results") -> Tuple[str, str]:
    """Generate and save detailed classification report.

    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.
        class_names: List of class names.
        name: Name for the output file.
        save_dir: Directory to save the report.

    Returns:
        Tuple (report_string, report_path).
    """

    os.makedirs(save_dir, exist_ok=True)

    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)

    report_path = os.path.join(save_dir, f"classification_report_{name}.txt")
    with open(report_path, 'w') as f:
        f.write(report)

    return report, report_path


def save_training_metrics(
    train_metrics_history: List[Dict],
    val_metrics_history: List[Dict],
    test_metrics: Dict,
    training_time: float,
    save_dir: str = "results",
) -> str:
    """Save epoch-wise training metrics and final test metrics to text.

    The file will contain per-epoch train/validation metrics followed by
    a block of final test metrics and overall training time.
    """

    os.makedirs(save_dir, exist_ok=True)

    metrics_path = os.path.join(save_dir, "training_metrics.txt")

    with open(metrics_path, "w") as f:
        f.write("=" * 80 + "\n")
        f.write("EPOCH-WISE TRAINING METRICS\n")
        f.write("=" * 80 + "\n\n")

        total_epochs = len(train_metrics_history)
        f.write(f"Total Training Time: {format_time(training_time)}\n")
        f.write(f"Total Epochs: {total_epochs}\n\n")

        for epoch_idx, (train_m, val_m) in enumerate(
            zip(train_metrics_history, val_metrics_history), start=1
        ):
            f.write(f"Epoch {epoch_idx}\n")
            f.write("-" * 80 + "\n")

            f.write("Train metrics:\n")
            for key, value in train_m.items():
                if isinstance(value, float):
                    f.write(f"  {key:28s}: {value:.6f}\n")
                else:
                    f.write(f"  {key:28s}: {value}\n")

            f.write("\nValidation metrics:\n")
            for key, value in val_m.items():
                if isinstance(value, float):
                    f.write(f"  {key:28s}: {value:.6f}\n")
                else:
                    f.write(f"  {key:28s}: {value}\n")

            f.write("\n")

        f.write("\n" + "=" * 80 + "\n")

        f.write("FINAL TEST METRICS\n")
        f.write("=" * 80 + "\n")
        for key, value in test_metrics.items():
            if isinstance(value, float):
                f.write(f"  {key:28s}: {value:.6f}\n")
            else:
                f.write(f"  {key:28s}: {value}\n")

    return metrics_path


def save_detailed_metrics(
    train_metrics_history: List[Dict],
    val_metrics_history: List[Dict],
    test_metrics: Dict,
    training_time: float,
    save_dir: str = "results",
    train_classification_report_path: str | None = None,
    test_classification_report_path: str | None = None,
) -> str:
    """Save detailed metrics history to JSON and summary text with reports."""

    os.makedirs(save_dir, exist_ok=True)

    metrics_path = os.path.join(save_dir, "detailed_metrics.json")
    text_path = os.path.join(save_dir, "detailed_metrics.txt")

    # Convert histories and metrics to plain Python types for JSON
    converted_train_history = []
    for metrics_dict in train_metrics_history:
        converted_dict = {}
        for key, value in metrics_dict.items():
            if isinstance(value, torch.Tensor):
                converted_dict[key] = value.item()
            else:
                converted_dict[key] = float(value) if not isinstance(value, str) else value
        converted_train_history.append(converted_dict)

    converted_val_history = []
    for metrics_dict in val_metrics_history:
        converted_dict = {}
        for key, value in metrics_dict.items():
            if isinstance(value, torch.Tensor):
                converted_dict[key] = value.item()
            else:
                converted_dict[key] = float(value) if not isinstance(value, str) else value
        converted_val_history.append(converted_dict)

    converted_test_metrics = {}
    for key, value in test_metrics.items():
        if isinstance(value, torch.Tensor):
            converted_test_metrics[key] = value.item()
        else:
            converted_test_metrics[key] = float(value) if not isinstance(value, str) else value

    detailed_metrics = {
        "train_history": converted_train_history,
        "val_history": converted_val_history,
        "test_metrics": converted_test_metrics,
        "training_time": training_time,
        "train_classification_report_path": train_classification_report_path,
        "test_classification_report_path": test_classification_report_path,
    }

    with open(metrics_path, "w") as f:
        json.dump(detailed_metrics, f, indent=4)

    # Build human-readable summary text
    final_train = converted_train_history[-1] if converted_train_history else {}

    best_val = {}
    if converted_val_history:
        if "top1_accuracy" in converted_val_history[0]:
            best_val = max(
                converted_val_history,
                key=lambda m: m.get("top1_accuracy", 0.0),
            )
        else:
            best_val = min(
                converted_val_history,
                key=lambda m: m.get("loss", float("inf")),
            )

    with open(text_path, "w") as f:
        f.write("=" * 80 + "\n")
        f.write("DETAILED METRICS SUMMARY\n")
        f.write("=" * 80 + "\n\n")

        f.write("TRAINING TIME\n")
        f.write("-" * 80 + "\n")
        f.write(f"Total Training Time (formatted): {format_time(training_time)}\n")
        f.write(f"Total Training Time (seconds): {training_time:.4f}\n")
        f.write(f"Total Epochs: {len(converted_train_history)}\n\n")

        f.write("FINAL TRAIN METRICS\n")
        f.write("-" * 80 + "\n")
        for key, value in final_train.items():
            if isinstance(value, float):
                f.write(f"{key:28s} : {value:.6f}\n")
            else:
                f.write(f"{key:28s} : {value}\n")

        f.write("\nBEST VALIDATION METRICS\n")
        f.write("-" * 80 + "\n")
        for key, value in best_val.items():
            if isinstance(value, float):
                f.write(f"{key:28s} : {value:.6f}\n")
            else:
                f.write(f"{key:28s} : {value}\n")

        f.write("\nTEST METRICS\n")
        f.write("-" * 80 + "\n")
        for key, value in converted_test_metrics.items():
            if isinstance(value, float):
                f.write(f"{key:28s} : {value:.6f}\n")
            else:
                f.write(f"{key:28s} : {value}\n")

        if train_classification_report_path and os.path.exists(
            train_classification_report_path
        ):
            f.write("\n" + "=" * 80 + "\n")
            f.write("TRAIN CLASSIFICATION REPORT\n")
            f.write("=" * 80 + "\n\n")
            try:
                with open(train_classification_report_path, "r") as rf:
                    f.write(rf.read())
            except OSError:
                f.write(f"[Could not read train report at {train_classification_report_path}]\n")

        if test_classification_report_path and os.path.exists(
            test_classification_report_path
        ):
            f.write("\n" + "=" * 80 + "\n")
            f.write("TEST CLASSIFICATION REPORT\n")
            f.write("=" * 80 + "\n\n")
            try:
                with open(test_classification_report_path, "r") as rf:
                    f.write(rf.read())
            except OSError:
                f.write(f"[Could not read test report at {test_classification_report_path}]\n")

    return metrics_path


def save_results_to_json(results: Dict,
                        save_dir: str = "results") -> str:
    """Save all results to a JSON file.

    Args:
        results: Dictionary of results to save.
        save_dir: Directory to save results.

    Returns:
        Path to saved JSON file.
    """

    os.makedirs(save_dir, exist_ok=True)

    results_path = os.path.join(save_dir, "results.json")

    # Convert tensors to Python types
    def convert_to_serializable(obj):
        if isinstance(obj, torch.Tensor):
            return obj.item() if obj.numel() == 1 else obj.tolist()
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (list, tuple)):
            return [convert_to_serializable(item) for item in obj]
        elif isinstance(obj, dict):
            return {key: convert_to_serializable(value) for key, value in obj.items()}
        return obj

    serializable_results = convert_to_serializable(results)

    with open(results_path, 'w') as f:
        json.dump(serializable_results, f, indent=4)

    return results_path


def save_model_summary(model: torch.nn.Module,
                      input_size: List[int],
                      file_path: Union[str, Path],
                      use_torchinfo: bool = False,
                      device=None) -> None:
    """Save model architecture summary to a text file.

    Args:
        model: PyTorch model.
        input_size: Input size [batch, channels, height, width].
        file_path: Path to save summary.
        use_torchinfo: Whether to use torchinfo library.
        device: Device for model summary.
    """

    os.makedirs(os.path.dirname(file_path) if os.path.dirname(file_path) else ".", exist_ok=True)

    with open(file_path, 'w') as f:
        # Write model architecture
        f.write("="*80 + "\n")
        f.write("MODEL ARCHITECTURE SUMMARY\n")
        f.write("="*80 + "\n\n")
        f.write(str(model))
        f.write("\n\n" + "="*80 + "\n")

        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        f.write(f"Total Parameters: {total_params:,}\n")
        f.write(f"Trainable Parameters: {trainable_params:,}\n")
        f.write("="*80 + "\n")


def compute_model_statistics(
    model: torch.nn.Module,
    input_size: Tuple[int, int, int] = (3, 224, 224),
    device: Union[str, torch.device] = "cpu",
) -> Dict[str, Union[str, float, int]]:
    """Compute FLOPs, total params, estimated memory, and avg inference time."""

    try:
        from ptflops import get_model_complexity_info  # type: ignore[import]

        dev_str = str(device)
        with (torch.cuda.device(0) if dev_str.startswith("cuda") else nullcontext()):
            flops, ptflops_params = get_model_complexity_info(
                model,
                input_size,
                as_strings=True,
                print_per_layer_stat=False,
            )
    except Exception:
        flops, ptflops_params = "N/A", "N/A"

    total_params = sum(p.numel() for p in model.parameters())
    estimated_memory_usage_bytes = total_params * 4

    dummy_input = torch.randn(1, *input_size).to(device)
    model = model.to(device)
    model.eval()

    with torch.no_grad():
        for _ in range(10):
            _ = model(dummy_input)

    start_time = time.time()
    with torch.no_grad():
        for _ in range(100):
            _ = model(dummy_input)
    end_time = time.time()
    avg_inference_time = (end_time - start_time) / 100.0

    stats: Dict[str, Union[str, float, int]] = {
        "flops": flops,
        "ptflops_params": ptflops_params,
        "total_params": total_params,
        "estimated_memory_usage_bytes": estimated_memory_usage_bytes,
        "avg_inference_time_seconds": avg_inference_time,
    }
    return stats


def _convert_to_serializable(obj):
    if isinstance(obj, dict):
        return {k: _convert_to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_convert_to_serializable(item) for item in list(obj)]
    if isinstance(obj, (np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.int32, np.int64)):
        return int(obj)
    if obj is None:
        return None
    return obj


def save_model_statistics(
    model: torch.nn.Module,
    save_dir: Union[str, Path],
    name: str = "Model_Statistics.txt",
    input_size: Tuple[int, int, int] = (3, 224, 224),
    device: Union[str, torch.device] = "cpu",
) -> str:
    os.makedirs(save_dir, exist_ok=True)
    stats = compute_model_statistics(model=model, input_size=input_size, device=device)
    path = os.path.join(save_dir, name)

    with open(path, "w") as f:
        json.dump(_convert_to_serializable(stats), f, indent=4)

    return path


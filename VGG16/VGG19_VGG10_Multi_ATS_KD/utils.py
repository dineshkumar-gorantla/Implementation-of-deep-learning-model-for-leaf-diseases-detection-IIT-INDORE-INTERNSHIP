"""Utility functions for training and evaluating Multi-ATS KD models."""

import os
import json
import time
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from contextlib import nullcontext
from pathlib import Path
from typing import Union
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    precision_recall_fscore_support,
    roc_auc_score,
)


def save_model(model: torch.nn.Module, target_dir: str | Path, model_name: str) -> None:
    """Save a PyTorch model to disk."""

    target_dir_path = Path(target_dir)
    target_dir_path.mkdir(parents=True, exist_ok=True)

    assert model_name.endswith(".pth") or model_name.endswith(".pt"), (
        "model_name should end with '.pt' or '.pth'"
    )
    model_save_path = target_dir_path / model_name

    print(f"[INFO] Saving model to: {model_save_path}")
    torch.save(obj=model.state_dict(), f=model_save_path)


def save_best_model(model: torch.nn.Module, target_dir: str | Path, model_name: str) -> None:
    """Save a PyTorch model checkpoint without printing status."""

    target_dir_path = Path(target_dir)
    target_dir_path.mkdir(parents=True, exist_ok=True)

    assert model_name.endswith(".pth") or model_name.endswith(".pt"), (
        "model_name should end with '.pt' or '.pth'"
    )
    model_save_path = target_dir_path / model_name
    torch.save(obj=model.state_dict(), f=model_save_path)


def calculate_topk_accuracy(output: torch.Tensor, target: torch.Tensor, topk=(1, 3)):
    """Calculate top-k accuracy for the specified k values."""

    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()

        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))

        return res


def calculate_comprehensive_metrics(y_true, y_pred, y_pred_proba, num_classes):
    """Compute precision/recall/F1 and AUC metrics."""

    if isinstance(y_true, torch.Tensor):
        y_true = y_true.cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.cpu().numpy()
    if isinstance(y_pred_proba, torch.Tensor):
        y_pred_proba = y_pred_proba.cpu().numpy()

    precision_micro, recall_micro, f1_micro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="micro", zero_division=0
    )
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    auc_metrics = {}
    if y_pred_proba is not None and y_pred_proba.shape[1] > 1:
        y_true_onehot = np.zeros((len(y_true), num_classes))
        for i, val in enumerate(y_true):
            y_true_onehot[i, val] = 1

        try:
            auc_micro = roc_auc_score(y_true_onehot, y_pred_proba, average="micro")
            auc_macro = roc_auc_score(y_true_onehot, y_pred_proba, average="macro")
            auc_weighted = roc_auc_score(y_true_onehot, y_pred_proba, average="weighted")
            auc_metrics = {
                "auc_micro": auc_micro,
                "auc_macro": auc_macro,
                "auc_weighted": auc_weighted,
            }
        except Exception:
            auc_metrics = {
                "auc_micro": 0.0,
                "auc_macro": 0.0,
                "auc_weighted": 0.0,
            }

    metrics = {
        "precision_micro": precision_micro,
        "precision_macro": precision_macro,
        "precision_weighted": precision_weighted,
        "recall_micro": recall_micro,
        "recall_macro": recall_macro,
        "recall_weighted": recall_weighted,
        "f1_micro": f1_micro,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
        **auc_metrics,
    }

    return metrics


def format_time(seconds: float) -> str:
    """Convert seconds to HH:MM:SS."""

    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def plot_training_curves(train_losses, val_losses, train_accuracies, val_accuracies, save_dir: str = "plots"):
    """Plot and save loss and accuracy curves."""

    os.makedirs(save_dir, exist_ok=True)

    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label="Train Loss", color="blue")
    plt.plot(val_losses, label="Validation Loss", color="red")
    plt.title("Loss Curves")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    loss_curve_path = os.path.join(save_dir, "loss_curve.png")
    plt.savefig(loss_curve_path, dpi=300, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.plot(train_accuracies, label="Train Accuracy", color="blue")
    plt.plot(val_accuracies, label="Validation Accuracy", color="red")
    plt.title("Accuracy Curves")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)
    acc_curve_path = os.path.join(save_dir, "accuracy_curve.png")
    plt.savefig(acc_curve_path, dpi=300, bbox_inches="tight")
    plt.close()

    return loss_curve_path, acc_curve_path


def plot_top1_top3_comparison(
    train_top1_accuracies,
    val_top1_accuracies,
    train_top3_accuracies,
    val_top3_accuracies,
    save_dir: str = "plots",
) -> str:
    """Plot Top-1 and Top-3 accuracy comparison curves."""

    os.makedirs(save_dir, exist_ok=True)

    plt.figure(figsize=(12, 8))
    epochs = range(len(train_top1_accuracies))

    plt.plot(epochs, train_top1_accuracies, "b-", label="Train Top-1", linewidth=2)
    plt.plot(epochs, val_top1_accuracies, "r-", label="Val Top-1", linewidth=2)
    plt.plot(epochs, train_top3_accuracies, "b--", label="Train Top-3", linewidth=2)
    plt.plot(epochs, val_top3_accuracies, "r--", label="Val Top-3", linewidth=2)

    plt.title("Top-1 and Top-3 Accuracies", fontsize=16)
    plt.xlabel("Epoch", fontsize=14)
    plt.ylabel("Accuracy (%)", fontsize=14)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.ylim(0, 100)

    plot_path = os.path.join(save_dir, "top1_top3_comparison.png")
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close()

    return plot_path


def generate_confusion_matrix(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    class_names,
    device: torch.device,
    name: str,
    save_dir: str = "plots",
):
    """Generate and save a confusion matrix heatmap."""

    model.eval()
    all_preds, all_targets = [], []

    with torch.inference_mode():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            logits = model(X)
            preds = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(y.cpu().numpy())

    cm = confusion_matrix(all_targets, all_preds)
    os.makedirs(save_dir, exist_ok=True)

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    conf_matrix_path = os.path.join(save_dir, name)
    plt.savefig(conf_matrix_path, dpi=300, bbox_inches="tight")
    plt.close()

    return conf_matrix_path, all_targets, all_preds


def generate_classification_report(
    y_true,
    y_pred,
    class_names,
    name: str,
    save_dir: str = "plots",
):
    """Generate and save a classification report text file."""

    report = classification_report(y_true, y_pred, target_names=class_names)
    os.makedirs(save_dir, exist_ok=True)
    report_path = os.path.join(save_dir, name)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    return report, report_path


def save_training_metrics(
    train_metrics_history,
    val_metrics_history,
    test_metrics,
    training_time,
    save_dir: str = "plots",
) -> str:
    """Save epoch-wise training and validation metrics plus final test metrics."""

    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, "training_metrics.txt")

    with open(path, "w", encoding="utf-8") as f:
        f.write("Epoch-wise Training and Validation Metrics:\n")
        for i in range(len(train_metrics_history)):
            f.write(f"Epoch {i+1}:\n")
            f.write(
                f"  Train Loss: {train_metrics_history[i]['loss']:.4f}, "
                f"Train Top-1: {train_metrics_history[i]['top1_accuracy']*100:.2f}%, "
                f"Train Top-3: {train_metrics_history[i]['top3_accuracy']*100:.2f}%\n"
            )
            f.write(
                f"  Val Loss: {val_metrics_history[i]['loss']:.4f}, "
                f"Val Top-1: {val_metrics_history[i]['top1_accuracy']*100:.2f}%, "
                f"Val Top-3: {val_metrics_history[i]['top3_accuracy']*100:.2f}%\n\n"
            )

        f.write(
            f"Final Test Loss: {test_metrics['loss']:.4f}, "
            f"Test Top-1: {test_metrics['top1_accuracy']*100:.2f}%, "
            f"Test Top-3: {test_metrics['top3_accuracy']*100:.2f}%\n"
        )
        f.write(f"Total training time: {format_time(training_time)}\n")

    return path


def format_metric_value(value):
    """Helper for pretty-printing metric values of various types."""

    if isinstance(value, (float, np.floating)):
        return f"{value:.4f}"
    if isinstance(value, (int, np.integer)):
        return f"{value}"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(format_metric_value(v) for v in value) + "]"
    if isinstance(value, np.ndarray):
        return "[" + ", ".join(format_metric_value(v) for v in value.flat) + "]"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{k}: {format_metric_value(v)}" for k, v in value.items()) + "}"
    return str(value)


def save_detailed_metrics(
    train_metrics_history,
    val_metrics_history,
    test_metrics,
    training_time,
    save_dir: str = "plots",
) -> str:
    """Save detailed metrics (final train, best val, test, times) to text file."""

    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, "detailed_metrics.txt")

    with open(path, "w", encoding="utf-8") as f:
        f.write("=" * 70 + "\n")
        f.write("TRAINING METRICS (Final Epoch)\n")
        f.write("=" * 70 + "\n\n")
        if train_metrics_history:
            final_train = train_metrics_history[-1]
            for k, v in final_train.items():
                f.write(f"  {k:<40} : {format_metric_value(v)}\n")
        else:
            f.write("  No training metrics available\n")

        f.write("\n" + "=" * 70 + "\n")
        f.write("VALIDATION METRICS (Best Epoch)\n")
        f.write("=" * 70 + "\n\n")
        if val_metrics_history:
            best_idx = min(
                range(len(val_metrics_history)),
                key=lambda i: val_metrics_history[i].get("loss", float("inf")),
            )
            best_val = val_metrics_history[best_idx]
            f.write(f"  Best epoch: {best_idx + 1}\n\n")
            for k, v in best_val.items():
                f.write(f"  {k:<40} : {format_metric_value(v)}\n")
        else:
            f.write("  No validation metrics available\n")

        f.write("\n" + "=" * 70 + "\n")
        f.write("TEST METRICS\n")
        f.write("=" * 70 + "\n\n")
        if test_metrics:
            for k, v in test_metrics.items():
                f.write(f"  {k:<40} : {format_metric_value(v)}\n")
        else:
            f.write("  No test metrics available\n")

        f.write("\n" + "=" * 70 + "\n")
        f.write("TRAINING TIME\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"  Total training time                : {format_time(training_time)}\n")
        if train_metrics_history:
            avg_time = training_time / len(train_metrics_history)
            f.write(f"  Average time per epoch             : {avg_time:.2f} seconds\n")
            f.write(f"  Total epochs                       : {len(train_metrics_history)}\n")

    return path


def save_results_to_json(results: dict, save_dir: str = "plots") -> str:
    """Serialize results dict to JSON on disk."""

    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, "results.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)
    return path


def save_model_summary(
    model: torch.nn.Module,
    input_size,
    file_path: Union[str, Path],
    use_torchinfo: bool = True,
    device: str | torch.device = "cpu",
) -> None:
    """Save a textual summary of a model architecture to a file."""

    os.makedirs(os.path.dirname(file_path) or ".", exist_ok=True)

    device = str(device)
    try:
        if use_torchinfo:
            from torchinfo import summary

            with open(file_path, "w", encoding="utf-8") as f:
                print(summary(model, input_size=input_size, device=device), file=f)
        else:
            from torchsummary import summary_string

            no_batch = input_size[1:] if len(input_size) > 3 else input_size
            report, _ = summary_string(model, input_size=no_batch, device=device)
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(report)
    except ImportError:
        print(
            "Warning: torchinfo/torchsummary not installed; skipping model summary generation."
        )
        return


def compute_model_statistics(
    model: torch.nn.Module,
    input_size: tuple[int, int, int] = (3, 224, 224),
    device: str | torch.device = "cpu",
) -> dict:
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
                verbose=False,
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

    return {
        "flops": flops,
        "ptflops_params": ptflops_params,
        "total_params": int(total_params),
        "estimated_memory_usage_bytes": int(estimated_memory_usage_bytes),
        "avg_inference_time_seconds": float(avg_inference_time),
    }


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
    save_dir: str | Path,
    name: str = "Model_Statistics.txt",
    input_size: tuple[int, int, int] = (3, 224, 224),
    device: str | torch.device = "cpu",
) -> str:
    """Compute and save model statistics as JSON text in the given directory."""

    os.makedirs(save_dir, exist_ok=True)
    stats = compute_model_statistics(model=model, input_size=input_size, device=device)
    path = os.path.join(save_dir, name)

    with open(path, "w") as f:
        json.dump(_convert_to_serializable(stats), f, indent=4)

    return path


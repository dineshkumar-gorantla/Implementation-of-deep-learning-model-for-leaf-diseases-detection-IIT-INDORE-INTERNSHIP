"""Utility functions for training, evaluation, metrics, and plotting.

Shared across the Resnet110_Resnet32_KD experiment for model saving,
metric calculation, plotting, and model statistics.
"""

import os
import json
import time
from pathlib import Path
from contextlib import nullcontext

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    precision_recall_fscore_support,
    roc_auc_score,
)


def save_model(model: torch.nn.Module, target_dir: str | Path, model_name: str):
    target_dir_path = Path(target_dir)
    target_dir_path.mkdir(parents=True, exist_ok=True)

    assert model_name.endswith(".pth") or model_name.endswith(".pt"), (
        "model_name should end with '.pt' or '.pth'"
    )
    model_save_path = target_dir_path / model_name
    print(f"[INFO] Saving model to: {model_save_path}")
    torch.save(obj=model.state_dict(), f=model_save_path)


def calculate_topk_accuracy(output, target, topk=(1, 3)):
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


def topk_accuracy(outputs, targets, topk=(1, 3)):
    topk_percent = calculate_topk_accuracy(outputs, targets, topk=topk)
    return [acc.item() / 100.0 for acc in topk_percent]


def calculate_comprehensive_metrics(y_true, y_pred, y_pred_proba, num_classes):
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
    precision_weighted, recall_weighted, f1_weighted, _ = (
        precision_recall_fscore_support(
            y_true, y_pred, average="weighted", zero_division=0
        )
    )

    auc_metrics = {}
    if y_pred_proba is not None and y_pred_proba.shape[1] > 1:
        y_true_onehot = np.zeros((len(y_true), num_classes))
        for i, val in enumerate(y_true):
            y_true_onehot[i, val] = 1

        try:
            auc_micro = roc_auc_score(y_true_onehot, y_pred_proba, average="micro")
            auc_macro = roc_auc_score(y_true_onehot, y_pred_proba, average="macro")
            auc_weighted = roc_auc_score(
                y_true_onehot, y_pred_proba, average="weighted"
            )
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


def format_time(seconds):
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    seconds = int(seconds % 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def plot_training_curves(
    train_losses,
    val_losses,
    train_accuracies,
    val_accuracies,
    save_dir: str = "plots",
) -> tuple:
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
    os.makedirs(save_dir, exist_ok=True)

    plt.figure(figsize=(10, 6))
    epochs = range(1, len(train_top1_accuracies) + 1)
    plt.plot(epochs, train_top1_accuracies, label="Train Top-1", color="blue")
    plt.plot(epochs, train_top3_accuracies, label="Train Top-3", color="cyan")
    plt.plot(epochs, val_top1_accuracies, label="Val Top-1", color="red")
    plt.plot(epochs, val_top3_accuracies, label="Val Top-3", color="orange")
    plt.title("Top-1 and Top-3 Accuracies Comparison")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy (%)")
    plt.legend()
    plt.grid(True)
    top1_top3_path = os.path.join(save_dir, "top1_top3_comparison.png")
    plt.savefig(top1_top3_path, dpi=300, bbox_inches="tight")
    plt.close()

    return top1_top3_path


def generate_confusion_matrix(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    class_names,
    device: torch.device,
    name: str = "confusion_matrix.png",
    save_dir: str = "plots",
):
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
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    conf_matrix_path = os.path.join(save_dir, name)
    plt.savefig(conf_matrix_path, dpi=300, bbox_inches="tight")
    plt.close()

    return conf_matrix_path, all_targets, all_preds


def generate_classification_report(
    y_true, y_pred, class_names, name, save_dir: str = "plots"
) -> tuple:
    report = classification_report(y_true, y_pred, target_names=class_names)
    os.makedirs(save_dir, exist_ok=True)
    report_path = os.path.join(save_dir, name)
    with open(report_path, "w") as f:
        f.write(report)
    return report, report_path


def save_model_summary(model: torch.nn.Module, save_dir: str | Path, name: str) -> str:
    """Save a simple text summary of the model architecture.

    If torchsummary is available, use it for a detailed layer-wise
    summary. Otherwise, fall back to writing the string representation
    of the model so training does not fail.
    """

    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, name)

    try:
        from torchsummary import summary  # type: ignore

        with open(path, "w") as f:
            def _print_fn(line: str):
                f.write(line + "\n")

            dummy_input_shape = (3, 224, 224)
            summary(model, input_size=dummy_input_shape, verbose=0, print_fn=_print_fn)
    except ModuleNotFoundError:
        with open(path, "w") as f:
            f.write(str(model))

    return path


def save_model_statistics(
    model: torch.nn.Module,
    save_dir: str | Path,
    name: str = "model_statistics.json",
    input_size: tuple[int, int, int] = (3, 224, 224),
    device: str | torch.device = "cpu",
) -> str:
    os.makedirs(save_dir, exist_ok=True)
    stats = compute_model_statistics(model=model, input_size=input_size, device=device)
    path = os.path.join(save_dir, name)

    with open(path, "w") as f:
        json.dump(_convert_to_serializable(stats), f, indent=4)

    return path


def save_training_metrics(
    train_metrics_history,
    val_metrics_history,
    test_metrics,
    training_time,
    save_dir: str = "plots",
) -> str:
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, "training_metrics.txt")

    with open(path, "w") as f:
        f.write("=" * 80 + "\n")
        f.write("TRAINING METRICS SUMMARY\n")
        f.write("=" * 80 + "\n\n")

        total_epochs = len(train_metrics_history)
        f.write(f"Total Training Time: {format_time(training_time)}\n")
        f.write(f"Total Epochs: {total_epochs}\n\n")

        # Epoch-wise train/validation metrics (log all keys that were computed)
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

    return path


def save_detailed_metrics(
    train_metrics_history,
    val_metrics_history,
    test_metrics,
    training_time,
    save_dir: str = "plots",
) -> str:
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, "detailed_metrics.txt")

    with open(path, "w") as f:
        f.write("TRAINING METRICS (Final Epoch):\n============================\n")
        for metric, value in train_metrics_history[-1].items():
            f.write(f"{metric}: {value:.4f}\n")

        f.write("\nVALIDATION METRICS (Best Epoch):\n==============================\n")
        best_val_epoch = min(
            range(len(val_metrics_history)),
            key=lambda i: val_metrics_history[i]["loss"],
        )
        best_val_metrics = val_metrics_history[best_val_epoch]
        for metric, value in best_val_metrics.items():
            f.write(f"{metric}: {value:.4f}\n")

        f.write("\nTEST METRICS:\n=============\n")
        for metric, value in test_metrics.items():
            f.write(f"{metric}: {value:.4f}\n")

        f.write("\nTRAINING TIME:\n=============\n")
        f.write(f"Total training time: {format_time(training_time)}\n")
        avg_time_per_epoch = training_time / len(train_metrics_history)
        f.write(f"Average time per epoch: {avg_time_per_epoch:.2f} seconds\n")

    return path


def save_results_to_json(results: dict, save_dir: str = "plots") -> str:
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, "results.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=4)
    return path


def save_best_model(model: torch.nn.Module, target_dir: str | Path, model_name: str):
    target_dir_path = Path(target_dir)
    target_dir_path.mkdir(parents=True, exist_ok=True)

    assert model_name.endswith(".pth") or model_name.endswith(".pt"), (
        "model_name should end with '.pt' or '.pth'"
    )
    model_save_path = target_dir_path / model_name
    torch.save(obj=model.state_dict(), f=model_save_path)

    return str(model_save_path)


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


def compute_model_statistics(
    model: torch.nn.Module,
    input_size: tuple[int, int, int] = (3, 224, 224),
    device: str | torch.device = "cpu",
) -> dict:
    try:
        from ptflops import get_model_complexity_info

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
        "total_params": total_params,
        "estimated_memory_bytes": estimated_memory_usage_bytes,
        "avg_inference_time_sec": avg_inference_time,
    }

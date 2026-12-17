"""Knowledge Distillation Engine with Logit Standardization (LS-KD)

This module implements the training loop for knowledge distillation with
logit standardization, which improves training stability and student performance.

**ENHANCED VERSION:** Generates comprehensive outputs including confusion matrices,
classification reports, training curves, and detailed metrics - just like the original project.
"""

import os
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm.auto import tqdm
from timeit import default_timer as timer
from utils import (
    calculate_topk_accuracy,
    calculate_comprehensive_metrics,
    format_time,
    plot_training_curves,
    plot_top1_top3_comparison,
    generate_confusion_matrix,
    generate_classification_report,
    save_training_metrics,
    save_detailed_metrics,
    save_results_to_json,
    save_model,
    save_best_model
)


def standardize_logits(logits: torch.Tensor, epsilon: float = 1e-8) -> torch.Tensor:
    """Standardize logits using z-score normalization.
    
    Logit Standardization helps stabilize training by normalizing the logits
    before softmax, reducing variance in gradient flow.
    
    Args:
        logits: Model output logits of shape (batch_size, num_classes)
        epsilon: Small value to prevent division by zero
        
    Returns:
        Standardized logits: (logits - mean) / (std + epsilon)
    """
    mean = logits.mean(dim=1, keepdim=True)
    std = logits.std(dim=1, keepdim=True)
    return (logits - mean) / (std + epsilon)


def train_step_logit_standardization_kd(
    teacher: torch.nn.Module,
    student: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    loss_fn: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    T: float,
    soft_target_loss_weight: float,
    ce_loss_weight: float,
    device: torch.device,
    use_logit_standardization: bool = True
) -> dict:
    """Performs one epoch of knowledge distillation training with logit standardization.
    
    Trains a student model using knowledge distillation from a pre-trained teacher model.
    The student learns from both the teacher's soft predictions and hard ground truth labels.
    Optionally applies logit standardization to improve training stability.

    Args:
        teacher: Pre-trained teacher model (frozen during training).
        student: Student model to be trained.
        dataloader: A DataLoader for the training dataset.
        loss_fn: Loss function for hard targets (typically CrossEntropyLoss).
        optimizer: Optimizer to update student model parameters.
        T: Temperature parameter for softmax distillation (typically 3-7).
        soft_target_loss_weight: Weight for soft target loss (teacher knowledge).
        ce_loss_weight: Weight for cross-entropy loss (hard labels).
        device: Device to perform computations on ("cpu" or "cuda").
        use_logit_standardization: Whether to apply logit standardization.

    Returns:
        A dictionary of training metrics for the epoch.
    """

    teacher.eval()
    student.train()

    train_loss = 0.0
    all_preds, all_targets, all_proba = [], [], []
    total_top1_acc, total_top3_acc = 0.0, 0.0

    for batch, (X, y) in enumerate(dataloader):
        X, y = X.to(device), y.to(device)

        with torch.no_grad():
            teacher_logits = teacher(X)
            if use_logit_standardization:
                teacher_logits = standardize_logits(teacher_logits)

        student_logits = student(X)
        if use_logit_standardization:
            student_logits_std = standardize_logits(student_logits)
        else:
            student_logits_std = student_logits

        soft_targets = torch.nn.functional.softmax(teacher_logits / T, dim=-1)
        soft_prob = torch.nn.functional.log_softmax(student_logits_std / T, dim=-1)

        soft_targets_loss = torch.sum(soft_targets * (soft_targets.log() - soft_prob)) / soft_prob.size(0) * (T**2)
        hard_targets_loss = loss_fn(student_logits, y)
        loss = soft_target_loss_weight * soft_targets_loss + ce_loss_weight * hard_targets_loss

        train_loss += loss.item()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        top1_acc, top3_acc = calculate_topk_accuracy(student_logits, y, topk=(1, 3))
        total_top1_acc += top1_acc.item()
        total_top3_acc += top3_acc.item()

        softmax_preds = torch.softmax(student_logits, dim=1)
        preds = torch.argmax(softmax_preds, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_targets.extend(y.cpu().numpy())
        all_proba.extend(softmax_preds.detach().cpu().numpy())

    num_batches = len(dataloader)
    avg_loss = train_loss / num_batches
    avg_top1_acc = total_top1_acc / num_batches
    avg_top3_acc = total_top3_acc / num_batches

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    all_proba = np.array(all_proba)
    num_classes = all_proba.shape[1] if len(all_proba) > 0 else 0

    comprehensive_metrics = calculate_comprehensive_metrics(
        all_targets, all_preds, all_proba, num_classes
    )

    metrics = {
        'loss': avg_loss,
        'accuracy': avg_top1_acc / 100.0,
        'top1_accuracy': avg_top1_acc / 100.0,
        'top3_accuracy': avg_top3_acc / 100.0,
        **comprehensive_metrics
    }

    return metrics


def test_step(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    loss_fn: torch.nn.Module,
    device: torch.device
) -> dict:
    """Evaluates the model on one epoch, returns comprehensive metrics."""

    model.eval()

    test_loss = 0.0
    all_preds, all_targets, all_proba = [], [], []
    total_top1_acc, total_top3_acc = 0.0, 0.0

    with torch.inference_mode():
        for batch, (X, y) in enumerate(dataloader):
            X, y = X.to(device), y.to(device)

            logits = model(X)
            loss = loss_fn(logits, y)
            test_loss += loss.item()

            top1_acc, top3_acc = calculate_topk_accuracy(logits, y, topk=(1, 3))
            total_top1_acc += top1_acc.item()
            total_top3_acc += top3_acc.item()

            softmax_preds = torch.softmax(logits, dim=1)
            preds = torch.argmax(softmax_preds, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(y.cpu().numpy())
            all_proba.extend(softmax_preds.detach().cpu().numpy())

    num_batches = len(dataloader)
    avg_loss = test_loss / num_batches
    avg_top1_acc = total_top1_acc / num_batches
    avg_top3_acc = total_top3_acc / num_batches

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    all_proba = np.array(all_proba)
    num_classes = all_proba.shape[1] if len(all_proba) > 0 else 0

    comprehensive_metrics = calculate_comprehensive_metrics(
        all_targets, all_preds, all_proba, num_classes
    )

    metrics = {
        'loss': avg_loss,
        'accuracy': avg_top1_acc / 100.0,
        'top1_accuracy': avg_top1_acc / 100.0,
        'top3_accuracy': avg_top3_acc / 100.0,
        **comprehensive_metrics
    }

    return metrics


def train_and_test_with_LS_KD(
    teacher: torch.nn.Module,
    student: torch.nn.Module,
    train_dataloader: torch.utils.data.DataLoader,
    test_dataloader: torch.utils.data.DataLoader,
    real_test_dataloader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: torch.nn.Module,
    epochs: int,
    T: float,
    soft_target_loss_weight: float,
    ce_loss_weight: float,
    device: torch.device,
    class_names: list,
    save_dir: str,
    use_logit_standardization: bool = True
):
    """Main training loop with Logit Standardization Knowledge Distillation."""

    results = {
        "train_loss": [],
        "train_acc": [],
        "test_loss": [],
        "test_acc": [],
        "real_test_loss": [],
        "real_test_acc": [],
    }

    train_metrics_history = []
    val_metrics_history = []

    start_time = timer()

    for epoch in tqdm(range(epochs), desc="Training LS-KD Student"):
        train_metrics = train_step_logit_standardization_kd(
            teacher=teacher,
            student=student,
            dataloader=train_dataloader,
            loss_fn=loss_fn,
            optimizer=optimizer,
            T=T,
            soft_target_loss_weight=soft_target_loss_weight,
            ce_loss_weight=ce_loss_weight,
            device=device,
            use_logit_standardization=use_logit_standardization,
        )

        val_metrics = test_step(
            model=student,
            dataloader=test_dataloader,
            loss_fn=loss_fn,
            device=device,
        )

        real_test_metrics = test_step(
            model=student,
            dataloader=real_test_dataloader,
            loss_fn=loss_fn,
            device=device,
        )

        results["train_loss"].append(train_metrics["loss"])
        results["train_acc"].append(train_metrics["accuracy"])
        results["test_loss"].append(val_metrics["loss"])
        results["test_acc"].append(val_metrics["accuracy"])
        results["real_test_loss"].append(real_test_metrics["loss"])
        results["real_test_acc"].append(real_test_metrics["accuracy"])

        train_metrics_history.append(train_metrics)
        val_metrics_history.append(val_metrics)

        print(
            f"Epoch {epoch+1}/{epochs} - "
            f"Train Loss: {train_metrics['loss']:.4f}, "
            f"Train Acc: {train_metrics['accuracy']*100:.2f}%, "
            f"Val Loss: {val_metrics['loss']:.4f}, "
            f"Val Acc: {val_metrics['accuracy']*100:.2f}%, "
            f"Test Acc: {real_test_metrics['accuracy']*100:.2f}%"
        )

    total_training_time = timer() - start_time
    print(f"\nTraining Complete - Total Time: {format_time(total_training_time)}")

    print("Generating LS-KD outputs...")

    # Test confusion matrix and classification report (real test set)
    final_cm_path, y_true, y_pred = generate_confusion_matrix(
        model=student,
        dataloader=real_test_dataloader,
        class_names=class_names,
        device=device,
        name="Test",
        save_dir=save_dir,
    )

    final_report, final_report_path = generate_classification_report(
        y_true=y_true,
        y_pred=y_pred,
        class_names=class_names,
        name="Test",
        save_dir=save_dir,
    )

    # Train confusion matrix and classification report
    train_cm_path, y_true_train, y_pred_train = generate_confusion_matrix(
        model=student,
        dataloader=train_dataloader,
        class_names=class_names,
        device=device,
        name="Train",
        save_dir=save_dir,
    )

    train_report, train_report_path = generate_classification_report(
        y_true=y_true_train,
        y_pred=y_pred_train,
        class_names=class_names,
        name="Train",
        save_dir=save_dir,
    )

    loss_curve_path, acc_curve_path = plot_training_curves(
        train_losses=results["train_loss"],
        val_losses=results["test_loss"],
        train_accuracies=results["train_acc"],
        val_accuracies=results["test_acc"],
        save_dir=save_dir,
    )

    train_top1 = [m["top1_accuracy"] * 100 for m in train_metrics_history]
    train_top3 = [m["top3_accuracy"] * 100 for m in train_metrics_history]
    val_top1 = [m["top1_accuracy"] * 100 for m in val_metrics_history]
    val_top3 = [m["top3_accuracy"] * 100 for m in val_metrics_history]

    top_comparison_path = plot_top1_top3_comparison(
        train_top1_accuracies=train_top1,
        val_top1_accuracies=val_top1,
        train_top3_accuracies=train_top3,
        val_top3_accuracies=val_top3,
        save_dir=save_dir,
    )

    metrics_path = save_training_metrics(
        train_metrics_history=train_metrics_history,
        val_metrics_history=val_metrics_history,
        test_metrics=real_test_metrics,
        training_time=total_training_time,
        save_dir=save_dir,
    )

    detailed_metrics_path = save_detailed_metrics(
        train_metrics_history=train_metrics_history,
        val_metrics_history=val_metrics_history,
        test_metrics=real_test_metrics,
        training_time=total_training_time,
        save_dir=save_dir,
    )

    results_json_path = save_results_to_json(results=results, save_dir=save_dir)

    save_model(
        model=student,
        target_dir=save_dir,
        model_name="student_model_ls_kd.pth",
    )

    print("LS-KD outputs generated:")
    print(f"  Confusion Matrix: {final_cm_path}")
    print(f"  Classification Report: {final_report_path}")
    print(f"  Loss Curves: {loss_curve_path}")
    print(f"  Accuracy Curves: {acc_curve_path}")
    print(f"  Top-1 vs Top-3: {top_comparison_path}")
    print(f"  Training Metrics: {metrics_path}")
    print(f"  Detailed Metrics: {detailed_metrics_path}")
    print(f"  Results JSON: {results_json_path}")

    # ========================================================================
    # FINAL SUMMARY
    # ========================================================================

    print(f"\n{'='*80}")
    print("✅ ALL OUTPUTS GENERATED SUCCESSFULLY!")
    print(f"{'='*80}\n")

    print("📁 Output Files Generated:")
    print(f"  1. ✓ Confusion Matrix: {final_cm_path}")
    print(f"  2. ✓ Classification Report: {final_report_path}")
    print(f"  3. ✓ Loss Curves: {loss_curve_path}")
    print(f"  4. ✓ Accuracy Curves: {acc_curve_path}")
    print(f"  5. ✓ Top-1 vs Top-3 Comparison: {top_comparison_path}")
    print(f"  6. ✓ Training Metrics Summary: {metrics_path}")
    print(f"  7. ✓ Detailed Metrics JSON: {detailed_metrics_path}")
    print(f"  8. ✓ Results Summary JSON: {results_json_path}")
    print(f"  9. ✓ Student Model: {save_dir}/student_model_ls_kd.pth")

    print(f"\n📊 Final Test Performance:")
    print(f"  • Test Loss: {real_test_metrics['loss']:.4f}")
    print(f"  • Test Accuracy: {real_test_metrics['accuracy']*100:.2f}%")
    print(f"  • Test Top-3 Accuracy: {real_test_metrics['top3_accuracy']*100:.2f}%")

    print(f"\n⏱️  Training Time: {format_time(total_training_time)}")
    print(f"📂 All results saved to: {save_dir}\n")
    print(f"{'='*80}\n")

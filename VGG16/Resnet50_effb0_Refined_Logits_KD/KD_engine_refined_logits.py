"""
Knowledge Distillation Engine with Refined Logits (KDRL)

This module implements knowledge distillation with refined logits, which applies
post-processing to logits to improve the quality of knowledge transfer from teacher
to student model.

**Refined Logits Approach:**
Instead of using raw logits directly, we apply transformations (scaling, centering, 
clipping) to make them more informative and stable for knowledge distillation.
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
    save_best_model,
)


def refine_logits(logits: torch.Tensor,
                  method: str = "center_scale",
                  temperature: float = 1.0,
                  epsilon: float = 1e-8) -> torch.Tensor:
    """Apply refinement transformations to logits for improved knowledge distillation."""

    if method == "center_scale":
        mean = logits.mean(dim=1, keepdim=True)
        std = logits.std(dim=1, keepdim=True)
        refined = (logits - mean) / (std + epsilon)
        return refined
    elif method == "scale_only":
        std = logits.std(dim=1, keepdim=True)
        refined = logits / (std + epsilon)
        return refined
    elif method == "center_only":
        mean = logits.mean(dim=1, keepdim=True)
        refined = logits - mean
        return refined
    elif method == "full_refine":
        mean = logits.mean(dim=1, keepdim=True)
        std = logits.std(dim=1, keepdim=True)
        refined = (logits - mean) / (std + epsilon)
        refined = torch.clamp(refined, min=-3.0, max=3.0)
        return refined
    elif method == "temperature_scale":
        refined = logits / (temperature + epsilon)
        return refined
    else:
        raise ValueError(f"Unknown refinement method: {method}")


def train_step_knowledge_distillation_refined_logits(
    teacher: torch.nn.Module,
    student: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    loss_fn: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    T: float,
    soft_target_loss_weight: float,
    ce_loss_weight: float,
    device: torch.device,
    refine_method: str = "center_scale",
) -> dict:
    """Performs one epoch of knowledge distillation training with refined logits."""

    teacher.eval()
    student.train()

    train_loss = 0.0
    all_preds, all_targets, all_proba = [], [], []
    total_top1_acc, total_top3_acc = 0.0, 0.0

    for batch, (X, y) in enumerate(dataloader):
        X, y = X.to(device), y.to(device)

        with torch.no_grad():
            teacher_logits = teacher(X)
            teacher_logits_refined = refine_logits(
                teacher_logits, method=refine_method, temperature=T
            )

        student_logits = student(X)
        student_logits_refined = refine_logits(
            student_logits, method=refine_method, temperature=T
        )

        soft_targets = torch.nn.functional.softmax(teacher_logits_refined / T, dim=-1)
        soft_prob = torch.nn.functional.log_softmax(student_logits_refined / T, dim=-1)

        soft_targets_loss = (
            torch.sum(soft_targets * (soft_targets.log() - soft_prob))
            / soft_prob.size(0)
            * (T ** 2)
        )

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
        "loss": avg_loss,
        "accuracy": avg_top1_acc / 100.0,
        "top1_accuracy": avg_top1_acc / 100.0,
        "top3_accuracy": avg_top3_acc / 100.0,
        **comprehensive_metrics,
    }

    return metrics


def test_step(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    loss_fn: torch.nn.Module,
    device: torch.device,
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
            all_proba.extend(softmax_preds.cpu().numpy())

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
        "loss": avg_loss,
        "accuracy": avg_top1_acc / 100.0,
        "top1_accuracy": avg_top1_acc / 100.0,
        "top3_accuracy": avg_top3_acc / 100.0,
        **comprehensive_metrics,
    }

    return metrics


def train_and_test_with_refined_logits_kd(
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
    refine_method: str = "center_scale",
) -> dict:
    """Train and evaluate student model using Refined Logits KD."""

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
    epochs_pbar = tqdm(
        range(epochs), desc=f"Training with Refined Logits KD ({refine_method})"
    )

    for epoch in epochs_pbar:
        print(f"\n{'='*80}")
        print(f"Epoch {epoch+1}/{epochs}")
        print(f"{'='*80}")

        train_metrics = train_step_knowledge_distillation_refined_logits(
            teacher=teacher,
            student=student,
            dataloader=train_dataloader,
            loss_fn=loss_fn,
            optimizer=optimizer,
            T=T,
            soft_target_loss_weight=soft_target_loss_weight,
            ce_loss_weight=ce_loss_weight,
            device=device,
            refine_method=refine_method,
        )

        test_metrics = test_step(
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
        results["test_loss"].append(test_metrics["loss"])
        results["test_acc"].append(test_metrics["accuracy"])
        results["real_test_loss"].append(real_test_metrics["loss"])
        results["real_test_acc"].append(real_test_metrics["accuracy"])

        train_metrics_history.append(train_metrics)
        val_metrics_history.append(test_metrics)

        print(
            f"\nTrain Loss: {train_metrics['loss']:.4f} | "
            f"Train Acc: {train_metrics['accuracy']*100:.2f}% | "
            f"Train Top-3: {train_metrics['top3_accuracy']*100:.2f}%"
        )
        print(
            f"Val Loss: {test_metrics['loss']:.4f} | "
            f"Val Acc: {test_metrics['accuracy']*100:.2f}% | "
            f"Val Top-3: {test_metrics['top3_accuracy']*100:.2f}%"
        )
        print(
            f"Test Loss: {real_test_metrics['loss']:.4f} | "
            f"Test Acc: {real_test_metrics['accuracy']*100:.2f}% | "
            f"Test Top-3: {real_test_metrics['top3_accuracy']*100:.2f}%"
        )

    end_time = timer()
    total_training_time = end_time - start_time

    print(f"\n{'='*80}")
    print(f"Training Complete - Total Time: {format_time(total_training_time)}")
    print(f"{'='*80}\n")

    print("Generating Comprehensive Outputs...")
    print("=" * 80)

    # 1. Generate Confusion Matrices and Classification Reports for Student
    print("✓ Generating Confusion Matrices and Classification Reports...")

    # Test (real_test_dataloader)
    final_cm_path, y_true_test, y_pred_test = generate_confusion_matrix(
        model=student,
        dataloader=real_test_dataloader,
        class_names=class_names,
        device=device,
        name="Test_confusion_matrix.png",
        save_dir=save_dir,
    )

    final_report_test, final_report_test_path = generate_classification_report(
        y_true=y_true_test,
        y_pred=y_pred_test,
        class_names=class_names,
        name="Test_classification_report.txt",
        save_dir=save_dir,
    )

    # Train (train_dataloader)
    train_cm_path, y_true_train, y_pred_train = generate_confusion_matrix(
        model=student,
        dataloader=train_dataloader,
        class_names=class_names,
        device=device,
        name="Train_confusion_matrix.png",
        save_dir=save_dir,
    )

    final_report_train, final_report_train_path = generate_classification_report(
        y_true=y_true_train,
        y_pred=y_pred_train,
        class_names=class_names,
        name="Train_classification_report.txt",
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

    # Also save standardized copies of the classification reports
    standard_test_report_path = os.path.join(save_dir, "test_classification_report.txt")
    with open(final_report_test_path, "r") as rf_src, open(standard_test_report_path, "w") as rf_dst:
        rf_dst.write(rf_src.read())

    standard_train_report_path = os.path.join(save_dir, "train_classification_report.txt")
    with open(final_report_train_path, "r") as rf_src, open(standard_train_report_path, "w") as rf_dst:
        rf_dst.write(rf_src.read())

    detailed_metrics_path = save_detailed_metrics(
        train_metrics_history=train_metrics_history,
        val_metrics_history=val_metrics_history,
        test_metrics=real_test_metrics,
        training_time=total_training_time,
        save_dir=save_dir,
        train_classification_report_path=final_report_train_path,
        test_classification_report_path=final_report_test_path,
    )

    results_json_path = save_results_to_json(results=results, save_dir=save_dir)

    save_model(
        model=student,
        target_dir=save_dir,
        model_name=f"student_model_refined_logits_kd_{refine_method}.pth",
    )

    print(f"\nFinal Test Performance:")
    print(f"  Test Loss: {real_test_metrics['loss']:.4f}")
    print(f"  Test Accuracy: {real_test_metrics['accuracy']*100:.2f}%")
    print(f"  Test Top-3 Accuracy: {real_test_metrics['top3_accuracy']*100:.2f}%")

    print(f"\nTraining Time: {format_time(total_training_time)}")
    print(f"All results saved to: {save_dir}")

    return results

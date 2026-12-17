"""
Knowledge Distillation Engine with Multi-Level Logit Distillation (MLLD) - FIXED

This module implements knowledge distillation with multi-level logit distillation,
which applies knowledge transfer at multiple intermediate layers with proper
dimension alignment between teacher and student.

**FIXED VERSION:** Handles dimension mismatches with alignment layers.
"""

import os
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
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


class DimensionAligner(torch.nn.Module):
    """Aligns feature dimensions between teacher and student intermediate outputs."""

    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.fc = torch.nn.Linear(input_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project features to output dimension with global pooling over spatial dims."""
        # If feature maps are 4D (N, C, H, W), first apply global average pooling
        # so we only keep channel-wise information instead of flattening H*W.
        if x.dim() == 4:
            x = x.mean(dim=(2, 3))  # [N, C]
        else:
            x = x.view(x.size(0), -1)
        return self.fc(x)


def compute_multi_level_kd_loss(
    teacher_outputs: tuple,
    student_outputs: tuple,
    target: torch.Tensor,
    loss_fn: torch.nn.Module,
    T: float,
    level_weights: list,
    ce_loss_weight: float,
    alignment_layers: dict = None
) -> dict:
    """Compute multi-level knowledge distillation loss with dimension alignment."""

    teacher_final, teacher_l1, teacher_l2, teacher_l3 = teacher_outputs
    student_final, student_l1, student_l2, student_l3 = student_outputs

    total_kd_loss = 0.0
    level_losses = {}

    if alignment_layers is None:
        alignment_layers = {}

    teacher_l1_aligned = teacher_l1
    student_l1_aligned = student_l1

    if 'level1' in alignment_layers:
        teacher_l1_aligned = alignment_layers['level1_teacher'](teacher_l1)
        student_l1_aligned = alignment_layers['level1_student'](student_l1)

    soft_targets_l1 = torch.nn.functional.softmax(teacher_l1_aligned / T, dim=-1)
    soft_prob_l1 = torch.nn.functional.log_softmax(student_l1_aligned / T, dim=-1)
    kd_loss_l1 = torch.sum(soft_targets_l1 * (soft_targets_l1.log() - soft_prob_l1)) / soft_prob_l1.size(0) * (T**2)
    level_losses['level1'] = kd_loss_l1.item()
    total_kd_loss += level_weights[0] * kd_loss_l1

    teacher_l2_aligned = teacher_l2
    student_l2_aligned = student_l2

    if 'level2' in alignment_layers:
        teacher_l2_aligned = alignment_layers['level2_teacher'](teacher_l2)
        student_l2_aligned = alignment_layers['level2_student'](student_l2)

    soft_targets_l2 = torch.nn.functional.softmax(teacher_l2_aligned / T, dim=-1)
    soft_prob_l2 = torch.nn.functional.log_softmax(student_l2_aligned / T, dim=-1)
    kd_loss_l2 = torch.sum(soft_targets_l2 * (soft_targets_l2.log() - soft_prob_l2)) / soft_prob_l2.size(0) * (T**2)
    level_losses['level2'] = kd_loss_l2.item()
    total_kd_loss += level_weights[1] * kd_loss_l2

    teacher_l3_aligned = teacher_l3
    student_l3_aligned = student_l3

    if 'level3' in alignment_layers:
        teacher_l3_aligned = alignment_layers['level3_teacher'](teacher_l3)
        student_l3_aligned = alignment_layers['level3_student'](student_l3)

    soft_targets_l3 = torch.nn.functional.softmax(teacher_l3_aligned / T, dim=-1)
    soft_prob_l3 = torch.nn.functional.log_softmax(student_l3_aligned / T, dim=-1)
    kd_loss_l3 = torch.sum(soft_targets_l3 * (soft_targets_l3.log() - soft_prob_l3)) / soft_prob_l3.size(0) * (T**2)
    level_losses['level3'] = kd_loss_l3.item()
    total_kd_loss += level_weights[2] * kd_loss_l3

    soft_targets_final = torch.nn.functional.softmax(teacher_final / T, dim=-1)
    soft_prob_final = torch.nn.functional.log_softmax(student_final / T, dim=-1)
    kd_loss_final = torch.sum(soft_targets_final * (soft_targets_final.log() - soft_prob_final)) / soft_prob_final.size(0) * (T**2)
    level_losses['final'] = kd_loss_final.item()
    total_kd_loss += level_weights[3] * kd_loss_final

    ce_loss = loss_fn(student_final, target)

    total_loss = (1 - ce_loss_weight) * total_kd_loss + ce_loss_weight * ce_loss

    loss_dict = {
        'total_loss': total_loss.item(),
        'kd_loss': total_kd_loss.item(),
        'ce_loss': ce_loss.item(),
        **level_losses
    }

    return total_loss, loss_dict


def train_step_multi_level_kd(
    teacher: torch.nn.Module,
    student: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    loss_fn: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    T: float,
    soft_target_loss_weight: float,
    ce_loss_weight: float,
    device: torch.device,
    level_weights: list = None,
    alignment_layers: dict = None
) -> dict:
    """Performs one epoch of multi-level knowledge distillation training."""

    if level_weights is None:
        level_weights = [0.25, 0.25, 0.25, 0.25]

    total_weight = sum(level_weights)
    level_weights = [w / total_weight for w in level_weights]

    teacher.eval()
    student.train()

    train_loss = 0.0
    all_preds, all_targets, all_proba = [], [], []
    total_top1_acc, total_top3_acc = 0.0, 0.0

    for batch, (X, y) in enumerate(dataloader):
        X, y = X.to(device), y.to(device)

        with torch.no_grad():
            teacher_outputs = teacher(X, return_intermediate=True)

        student_outputs = student(X, return_intermediate=True)

        loss, loss_dict = compute_multi_level_kd_loss(
            teacher_outputs=teacher_outputs,
            student_outputs=student_outputs,
            target=y,
            loss_fn=loss_fn,
            T=T,
            level_weights=level_weights,
            ce_loss_weight=ce_loss_weight,
            alignment_layers=alignment_layers
        )

        train_loss += loss_dict['total_loss']

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        student_final = student_outputs[0]
        top1_acc, top3_acc = calculate_topk_accuracy(student_final, y, topk=(1, 3))
        total_top1_acc += top1_acc.item()
        total_top3_acc += top3_acc.item()

        softmax_preds = torch.softmax(student_final, dim=1)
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
    """Evaluates the model on one epoch."""

    model.eval()

    test_loss = 0.0
    all_preds, all_targets, all_proba = [], [], []
    total_top1_acc, total_top3_acc = 0.0, 0.0

    with torch.inference_mode():
        for batch, (X, y) in enumerate(dataloader):
            X, y = X.to(device), y.to(device)

            logits = model(X, return_intermediate=False)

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


def train_and_test_with_mlld(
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
    level_weights: list = None
):
    """Main training loop with Multi-Level Logit Distillation (FIXED version)."""

    if level_weights is None:
        level_weights = [0.25, 0.25, 0.25, 0.25]

    print("\nCreating Dimension Alignment Layers...")

    alignment_layers = {}

    sample_X, _ = next(iter(train_dataloader))
    sample_X = sample_X.to(device)

    with torch.no_grad():
        teacher_sample = teacher(sample_X, return_intermediate=True)
        student_sample = student(sample_X, return_intermediate=True)

    # Use channel dimensions for alignment layers (after global pooling in DimensionAligner)
    teacher_l1_dim = teacher_sample[1].shape[1]
    teacher_l2_dim = teacher_sample[2].shape[1]
    teacher_l3_dim = teacher_sample[3].shape[1]

    student_l1_dim = student_sample[1].shape[1]
    student_l2_dim = student_sample[2].shape[1]
    student_l3_dim = student_sample[3].shape[1]

    print(f"  Teacher dimensions (channels): L1={teacher_l1_dim}, L2={teacher_l2_dim}, L3={teacher_l3_dim}")
    print(f"  Student dimensions (channels): L1={student_l1_dim}, L2={student_l2_dim}, L3={student_l3_dim}")

    common_dim = 512

    alignment_layers['level1_teacher'] = DimensionAligner(teacher_l1_dim, common_dim).to(device)
    alignment_layers['level1_student'] = DimensionAligner(student_l1_dim, common_dim).to(device)

    alignment_layers['level2_teacher'] = DimensionAligner(teacher_l2_dim, common_dim).to(device)
    alignment_layers['level2_student'] = DimensionAligner(student_l2_dim, common_dim).to(device)

    alignment_layers['level3_teacher'] = DimensionAligner(teacher_l3_dim, common_dim).to(device)
    alignment_layers['level3_student'] = DimensionAligner(student_l3_dim, common_dim).to(device)

    alignment_layers['level1'] = True
    alignment_layers['level2'] = True
    alignment_layers['level3'] = True

    alignment_params = []
    for key, layer in alignment_layers.items():
        if hasattr(layer, 'parameters'):
            alignment_params.extend(layer.parameters())

    if alignment_params:
        for param in alignment_params:
            optimizer.add_param_group({'params': [param]})

    print(f"  Common dimension for alignment: {common_dim}")
    print("  Alignment layers created and added to optimizer\n")

    results = {
        "train_loss": [],
        "train_acc": [],
        "test_loss": [],
        "test_acc": [],
        "real_test_loss": [],
        "real_test_acc": []
    }

    train_metrics_history = []
    val_metrics_history = []

    start_time = timer()
    print(f"\nStarting MLLD Student training for {epochs} epochs (with alignment)...")

    for epoch in range(epochs):
        print(f"\n{'='*80}")
        print(f"Epoch {epoch+1}/{epochs}")
        print(f"{'='*80}")

        print("  -> Running train_step_multi_level_kd() ...", flush=True)
        train_metrics = train_step_multi_level_kd(
            teacher=teacher,
            student=student,
            dataloader=train_dataloader,
            loss_fn=loss_fn,
            optimizer=optimizer,
            T=T,
            soft_target_loss_weight=soft_target_loss_weight,
            ce_loss_weight=ce_loss_weight,
            device=device,
            level_weights=level_weights,
            alignment_layers=alignment_layers
        )
        print("  -> Finished train_step_multi_level_kd()", flush=True)

        print("  -> Running validation test_step() ...", flush=True)
        test_metrics = test_step(
            model=student,
            dataloader=test_dataloader,
            loss_fn=loss_fn,
            device=device
        )
        print("  -> Finished validation test_step()", flush=True)

        print("  -> Running real test_step() ...", flush=True)
        real_test_metrics = test_step(
            model=student,
            dataloader=real_test_dataloader,
            loss_fn=loss_fn,
            device=device
        )
        print("  -> Finished real test_step()", flush=True)

        results["train_loss"].append(train_metrics["loss"])
        results["train_acc"].append(train_metrics["accuracy"])
        results["test_loss"].append(test_metrics["loss"])
        results["test_acc"].append(test_metrics["accuracy"])
        results["real_test_loss"].append(real_test_metrics["loss"])
        results["real_test_acc"].append(real_test_metrics["accuracy"])

        train_metrics_history.append(train_metrics)
        val_metrics_history.append(test_metrics)

        print(f"\nTrain Loss: {train_metrics['loss']:.4f} | "
              f"Train Acc: {train_metrics['accuracy']*100:.2f}% | "
              f"Train Top-3: {train_metrics['top3_accuracy']*100:.2f}%")
        print(f"Val Loss: {test_metrics['loss']:.4f} | "
              f"Val Acc: {test_metrics['accuracy']*100:.2f}% | "
              f"Val Top-3: {test_metrics['top3_accuracy']*100:.2f}%")
        print(f"Test Loss: {real_test_metrics['loss']:.4f} | "
              f"Test Acc: {real_test_metrics['accuracy']*100:.2f}% | "
              f"Test Top-3: {real_test_metrics['top3_accuracy']*100:.2f}%")

    end_time = timer()
    total_training_time = end_time - start_time

    print(f"\n{'='*80}")
    print(f"Training Complete - Total Time: {format_time(total_training_time)}")
    print(f"{'='*80}\n")

    print("Generating Comprehensive Outputs...")
    print("="*80)

    # Test (real test dataloader)
    final_cm_path, y_true_test, y_pred_test = generate_confusion_matrix(
        model=student,
        dataloader=real_test_dataloader,
        class_names=class_names,
        device=device,
        name="Test_confusion_matrix.png",
        save_dir=save_dir
    )

    final_report_test, final_report_test_path = generate_classification_report(
        y_true=y_true_test,
        y_pred=y_pred_test,
        class_names=class_names,
        name="Test_classification_report.txt",
        save_dir=save_dir
    )

    # Train
    train_cm_path, y_true_train, y_pred_train = generate_confusion_matrix(
        model=student,
        dataloader=train_dataloader,
        class_names=class_names,
        device=device,
        name="Train_confusion_matrix.png",
        save_dir=save_dir
    )

    final_report_train, final_report_train_path = generate_classification_report(
        y_true=y_true_train,
        y_pred=y_pred_train,
        class_names=class_names,
        name="Train_classification_report.txt",
        save_dir=save_dir
    )

    loss_curve_path, acc_curve_path = plot_training_curves(
        train_losses=results["train_loss"],
        val_losses=results["test_loss"],
        train_accuracies=results["train_acc"],
        val_accuracies=results["test_acc"],
        save_dir=save_dir
    )

    train_top1 = [m['top1_accuracy']*100 for m in train_metrics_history]
    train_top3 = [m['top3_accuracy']*100 for m in train_metrics_history]
    val_top1 = [m['top1_accuracy']*100 for m in val_metrics_history]
    val_top3 = [m['top3_accuracy']*100 for m in val_metrics_history]

    top_comparison_path = plot_top1_top3_comparison(
        train_top1_accuracies=train_top1,
        val_top1_accuracies=val_top1,
        train_top3_accuracies=train_top3,
        val_top3_accuracies=val_top3,
        save_dir=save_dir
    )

    metrics_path = save_training_metrics(
        train_metrics_history=train_metrics_history,
        val_metrics_history=val_metrics_history,
        test_metrics=real_test_metrics,
        training_time=total_training_time,
        save_dir=save_dir
    )

    # Save standardized copies of classification reports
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

    results_json_path = save_results_to_json(
        results=results,
        save_dir=save_dir
    )

    save_model(
        model=student,
        target_dir=save_dir,
        model_name="student_model_mlld.pth"
    )

    print(f"\nFinal Test Performance:")
    print(f"  Test Loss: {real_test_metrics['loss']:.4f}")
    print(f"  Test Accuracy: {real_test_metrics['accuracy']*100:.2f}%")
    print(f"  Test Top-3 Accuracy: {real_test_metrics['top3_accuracy']*100:.2f}%")

    print(f"\nTraining Time: {format_time(total_training_time)}")
    print(f"All results saved to: {save_dir}\n")

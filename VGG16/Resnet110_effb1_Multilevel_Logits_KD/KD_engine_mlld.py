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


class DimensionAligner(torch.nn.Module):
    """
    Aligns feature dimensions between teacher and student intermediate outputs.
    
    Teacher and student networks may have different channel dimensions at
    corresponding layers. This module projects features to a common dimension.
    """
    
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.fc = torch.nn.Linear(input_dim, output_dim)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project features to output dimension with global pooling over spatial dims."""
        # If feature maps are 4D (N, C, H, W), apply global average pooling first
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
    """
    Compute multi-level knowledge distillation loss with dimension alignment.
    
    MLLD loss combines distillation losses from multiple intermediate layers:
    - Level 1: Early layer features
    - Level 2: Middle layer features  
    - Level 3: Late layer features
    - Final: Output layer
    
    Args:
        teacher_outputs: Tuple of (final_logits, level1, level2, level3)
        student_outputs: Tuple of (final_logits, level1, level2, level3)
        target: Ground truth labels
        loss_fn: CE loss function
        T: Temperature for KD
        level_weights: Weights for each level [w1, w2, w3, w_final]
        ce_loss_weight: Weight for CE loss
        alignment_layers: Dict of alignment layers for dimension matching
        
    Returns:
        Tuple of (total_loss, loss_dict)
    """
    
    teacher_final, teacher_l1, teacher_l2, teacher_l3 = teacher_outputs
    student_final, student_l1, student_l2, student_l3 = student_outputs
    
    total_kd_loss = 0.0
    level_losses = {}
    
    if alignment_layers is None:
        alignment_layers = {}
    
    # ========================================================================
    # LEVEL 1 KD LOSS
    # ========================================================================
    # Align dimensions if needed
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
    
    # ========================================================================
    # LEVEL 2 KD LOSS
    # ========================================================================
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
    
    # ========================================================================
    # LEVEL 3 KD LOSS
    # ========================================================================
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
    
    # ========================================================================
    # FINAL LEVEL KD LOSS
    # ========================================================================
    soft_targets_final = torch.nn.functional.softmax(teacher_final / T, dim=-1)
    soft_prob_final = torch.nn.functional.log_softmax(student_final / T, dim=-1)
    kd_loss_final = torch.sum(soft_targets_final * (soft_targets_final.log() - soft_prob_final)) / soft_prob_final.size(0) * (T**2)
    level_losses['final'] = kd_loss_final.item()
    total_kd_loss += level_weights[3] * kd_loss_final
    
    # ========================================================================
    # CE LOSS (only on final logits)
    # ========================================================================
    ce_loss = loss_fn(student_final, target)
    
    # ========================================================================
    # COMBINED LOSS
    # ========================================================================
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
    """
    Performs one epoch of multi-level knowledge distillation training.
    
    With proper dimension alignment for intermediate layers.

    Args:
        teacher: Pre-trained teacher model (frozen).
        student: Student model to be trained.
        dataloader: DataLoader for training dataset.
        loss_fn: Loss function for hard targets.
        optimizer: Optimizer to update student.
        T: Temperature parameter for softmax.
        soft_target_loss_weight: Weight for KD loss.
        ce_loss_weight: Weight for CE loss.
        device: Device for computation.
        level_weights: Weights for each level.
        alignment_layers: Dimension alignment layers.

    Returns:
        Dictionary of training metrics.
    """
    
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
    """
    Main training loop with Multi-Level Logit Distillation (FIXED version).
    
    ✅ Generates comprehensive outputs including confusion matrices, 
    classification reports, training curves, and detailed metrics.
    
    ✅ FIXED: Handles dimension mismatches between teacher and student
              intermediate layers with alignment networks.

    Args:
        teacher: Pre-trained teacher model.
        student: Student model to train.
        train_dataloader: Training DataLoader.
        test_dataloader: Validation DataLoader.
        real_test_dataloader: Test DataLoader.
        optimizer: Optimizer for student.
        loss_fn: Loss function.
        epochs: Number of training epochs.
        T: Temperature for KD.
        soft_target_loss_weight: Weight for KD loss.
        ce_loss_weight: Weight for CE loss.
        device: Device for computation.
        class_names: List of class names.
        save_dir: Directory to save results.
        level_weights: Weights for each level.
    """
    
    if level_weights is None:
        level_weights = [0.25, 0.25, 0.25, 0.25]
    
    # ========================================================================
    # CREATE DIMENSION ALIGNMENT LAYERS
    # ========================================================================
    print("\n📏 Creating Dimension Alignment Layers...")
    
    alignment_layers = {}
    
    # Get sample batch to determine dimensions
    sample_X, _ = next(iter(train_dataloader))
    sample_X = sample_X.to(device)
    
    with torch.no_grad():
        teacher_sample = teacher(sample_X, return_intermediate=True)
        student_sample = student(sample_X, return_intermediate=True)
    
    # Get dimensions
    teacher_l1_dim = teacher_sample[1].shape[1]  # Level 1
    teacher_l2_dim = teacher_sample[2].shape[1]  # Level 2
    teacher_l3_dim = teacher_sample[3].shape[1]  # Level 3
    
    student_l1_dim = student_sample[1].shape[1]
    student_l2_dim = student_sample[2].shape[1]
    student_l3_dim = student_sample[3].shape[1]
    
    print(f"  Teacher dimensions: L1={teacher_l1_dim}, L2={teacher_l2_dim}, L3={teacher_l3_dim}")
    print(f"  Student dimensions: L1={student_l1_dim}, L2={student_l2_dim}, L3={student_l3_dim}")
    
    # Create alignment layers to common dimension
    common_dim = max(teacher_l1_dim, student_l1_dim)
    
    alignment_layers['level1_teacher'] = DimensionAligner(teacher_l1_dim, common_dim).to(device)
    alignment_layers['level1_student'] = DimensionAligner(student_l1_dim, common_dim).to(device)
    
    alignment_layers['level2_teacher'] = DimensionAligner(teacher_l2_dim, common_dim).to(device)
    alignment_layers['level2_student'] = DimensionAligner(student_l2_dim, common_dim).to(device)
    
    alignment_layers['level3_teacher'] = DimensionAligner(teacher_l3_dim, common_dim).to(device)
    alignment_layers['level3_student'] = DimensionAligner(student_l3_dim, common_dim).to(device)
    
    # Mark 'level' keys
    alignment_layers['level1'] = True
    alignment_layers['level2'] = True
    alignment_layers['level3'] = True
    
    # Add alignment layer parameters to optimizer
    alignment_params = []
    for key, layer in alignment_layers.items():
        if hasattr(layer, 'parameters'):
            alignment_params.extend(layer.parameters())
    
    if alignment_params:
        for param in alignment_params:
            optimizer.add_param_group({'params': [param]})
    
    print(f"  Common dimension for alignment: {common_dim}")
    print("  ✓ Alignment layers created and added to optimizer\n")
    
    # ========================================================================
    # TRAINING
    # ========================================================================
    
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
    
    # ========================================================================
    # GENERATE OUTPUTS
    # ========================================================================
    
    print(" Generating Comprehensive Outputs...")
    print("="*80)

    # Real test confusion matrix and classification report
    print(" Generating Real Test Confusion Matrix and Classification Report...")
    final_cm_path, y_true, y_pred = generate_confusion_matrix(
        model=student,
        dataloader=real_test_dataloader,
        class_names=class_names,
        device=device,
        name="student_mlld_test",
        save_dir=save_dir
    )

    final_report, final_report_path = generate_classification_report(
        y_true=y_true,
        y_pred=y_pred,
        class_names=class_names,
        name="student_mlld_test",
        save_dir=save_dir
    )
    print(f"\n{final_report}")

    # Train confusion matrix and classification report
    print(" Generating Train Confusion Matrix and Classification Report...")
    train_cm_path, y_true_train, y_pred_train = generate_confusion_matrix(
        model=student,
        dataloader=train_dataloader,
        class_names=class_names,
        device=device,
        name="student_mlld_train",
        save_dir=save_dir,
    )

    final_report_train, final_report_train_path = generate_classification_report(
        y_true=y_true_train,
        y_pred=y_pred_train,
        class_names=class_names,
        name="student_mlld_train",
        save_dir=save_dir,
    )
    
    print(" Generating Training Curves...")
    loss_curve_path, acc_curve_path = plot_training_curves(
        train_losses=results["train_loss"],
        val_losses=results["test_loss"],
        train_accuracies=results["train_acc"],
        val_accuracies=results["test_acc"],
        save_dir=save_dir
    )
    
    print("✓ Generating Top-1 vs Top-3 Comparison...")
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
    
    print("✓ Saving Training Metrics Summary...")
    metrics_path = save_training_metrics(
        train_metrics_history=train_metrics_history,
        val_metrics_history=val_metrics_history,
        test_metrics=real_test_metrics,
        training_time=total_training_time,
        save_dir=save_dir
    )
    
    print("✓ Saving Detailed Metrics to JSON and TXT...")
    detailed_metrics_json_path = save_detailed_metrics(
        train_metrics_history=train_metrics_history,
        val_metrics_history=val_metrics_history,
        test_metrics=real_test_metrics,
        training_time=total_training_time,
        save_dir=save_dir
    )

    # Derive a simple human-readable detailed_metrics.txt from the JSON
    detailed_metrics_txt_path = os.path.join(save_dir, "detailed_metrics.txt")
    try:
        with open(detailed_metrics_json_path, "r") as jf, open(detailed_metrics_txt_path, "w") as tf:
            tf.write(jf.read())
    except OSError:
        detailed_metrics_txt_path = detailed_metrics_json_path
    
    print("✓ Saving Results Summary...")
    results_json_path = save_results_to_json(
        results=results,
        save_dir=save_dir
    )
    
    print("✓ Saving Student Model...")
    save_model(
        model=student,
        target_dir=save_dir,
        model_name="student_model_mlld.pth"
    )
    
    # ========================================================================
    # FINAL SUMMARY
    # ========================================================================
    
    print(f"\n{'='*80}")
    print("✅ ALL OUTPUTS GENERATED SUCCESSFULLY!")
    print(f"{'='*80}\n")
    
    # Also create standard-named copies for test/train classification reports
    standard_test_report_path = os.path.join(save_dir, "Test_classification_report.txt")
    with open(final_report_path, "r") as rf_src, open(standard_test_report_path, "w") as rf_dst:
        rf_dst.write(rf_src.read())

    standard_train_report_path = os.path.join(save_dir, "Train_classification_report.txt")
    with open(final_report_train_path, "r") as rf_src, open(standard_train_report_path, "w") as rf_dst:
        rf_dst.write(rf_src.read())

    print("📁 Output Files Generated:")
    print(f"  1. ✓ Confusion Matrix (test): {final_cm_path}")
    print(f"  2. ✓ Classification Report (test): {final_report_path}")
    print(f"  3. ✓ Loss Curves: {loss_curve_path}")
    print(f"  4. ✓ Accuracy Curves: {acc_curve_path}")
    print(f"  5. ✓ Top-1 vs Top-3 Comparison: {top_comparison_path}")
    print(f"  6. ✓ Training Metrics Summary: {metrics_path}")
    print(f"  7. ✓ Detailed Metrics JSON: {detailed_metrics_json_path}")
    print(f"  8. ✓ Detailed Metrics TXT: {detailed_metrics_txt_path}")
    print(f"  9. ✓ Results Summary JSON: {results_json_path}")
    print(f" 10. ✓ Student Model: {save_dir}/student_model_mlld.pth")
    
    print(f"\n📊 Final Test Performance:")
    print(f"  • Test Loss: {real_test_metrics['loss']:.4f}")
    print(f"  • Test Accuracy: {real_test_metrics['accuracy']*100:.2f}%")
    print(f"  • Test Top-3 Accuracy: {real_test_metrics['top3_accuracy']*100:.2f}%")
    
    print(f"\n🎯 Multi-Level Distillation Configuration:")
    print(f"  • Level 1 weight: {level_weights[0]:.3f}")
    print(f"  • Level 2 weight: {level_weights[1]:.3f}")
    print(f"  • Level 3 weight: {level_weights[2]:.3f}")
    print(f"  • Final weight: {level_weights[3]:.3f}")
    
    print(f"\n📏 Dimension Alignment:")
    print(f"  • Common dimension: {common_dim}")
    print(f"  • Teacher L1: {teacher_l1_dim} → {common_dim}")
    print(f"  • Teacher L2: {teacher_l2_dim} → {common_dim}")
    print(f"  • Teacher L3: {teacher_l3_dim} → {common_dim}")
    print(f"  • Student L1: {student_l1_dim} → {common_dim}")
    print(f"  • Student L2: {student_l2_dim} → {common_dim}")
    print(f"  • Student L3: {student_l3_dim} → {common_dim}")
    
    print(f"\n⏱️  Training Time: {format_time(total_training_time)}")
    print(f"📂 All results saved to: {save_dir}\n")
    print(f"{'='*80}\n")

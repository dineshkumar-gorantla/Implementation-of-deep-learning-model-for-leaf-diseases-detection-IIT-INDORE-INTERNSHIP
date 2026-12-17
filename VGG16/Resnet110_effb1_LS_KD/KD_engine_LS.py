"""
Knowledge Distillation Engine with Logit Standardization (LS-KD)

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
    """
    Standardize logits using z-score normalization.
    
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
    """
    Performs one epoch of knowledge distillation training with logit standardization.
    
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

    # Set model modes: teacher in eval, student in training
    teacher.eval()
    student.train()

    # Initialize accumulators for loss and accuracy
    train_loss = 0.0
    all_preds, all_targets, all_proba = [], [], []
    total_top1_acc, total_top3_acc = 0.0, 0.0

    # Loop through data loader batches
    for batch, (X, y) in enumerate(dataloader):
        # Move batch data to computation device
        X, y = X.to(device), y.to(device)

        # Forward pass with teacher (no gradient computation)
        with torch.no_grad():
            teacher_logits = teacher(X)
            
            # Apply logit standardization if enabled
            if use_logit_standardization:
                teacher_logits = standardize_logits(teacher_logits)

        # Forward pass with student
        student_logits = student(X)
        
        # Apply logit standardization if enabled
        if use_logit_standardization:
            student_logits_std = standardize_logits(student_logits)
        else:
            student_logits_std = student_logits

        # Calculate soft targets using temperature scaling
        soft_targets = torch.nn.functional.softmax(teacher_logits / T, dim=-1)
        soft_prob = torch.nn.functional.log_softmax(student_logits_std / T, dim=-1)

        # Calculate soft target loss (KL divergence)
        # Scaled by T^2 as recommended in Hinton's distillation paper
        soft_targets_loss = torch.sum(soft_targets * (soft_targets.log() - soft_prob)) / soft_prob.size(0) * (T**2)

        # Calculate hard target loss (standard cross-entropy with true labels)
        hard_targets_loss = loss_fn(student_logits, y)

        # Combined weighted loss for knowledge distillation
        loss = soft_target_loss_weight * soft_targets_loss + ce_loss_weight * hard_targets_loss

        # Accumulate scalar loss value
        train_loss += loss.item()

        # Zero gradients before backward pass
        optimizer.zero_grad()

        # Backpropagate to compute gradients
        loss.backward()

        # Update student model parameters
        optimizer.step()

        # Calculate top-k accuracies using student predictions
        top1_acc, top3_acc = calculate_topk_accuracy(student_logits, y, topk=(1, 3))
        total_top1_acc += top1_acc.item()
        total_top3_acc += top3_acc.item()

        # Store predictions and targets for comprehensive metrics
        softmax_preds = torch.softmax(student_logits, dim=1)
        preds = torch.argmax(softmax_preds, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_targets.extend(y.cpu().numpy())
        all_proba.extend(softmax_preds.detach().cpu().numpy())

    # Compute average metrics
    num_batches = len(dataloader)
    avg_loss = train_loss / num_batches
    avg_top1_acc = total_top1_acc / num_batches
    avg_top3_acc = total_top3_acc / num_batches

    # Calculate comprehensive metrics
    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    all_proba = np.array(all_proba)
    num_classes = all_proba.shape[1] if len(all_proba) > 0 else 0

    comprehensive_metrics = calculate_comprehensive_metrics(
        all_targets, all_preds, all_proba, num_classes
    )

    # Combine all metrics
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
    """
    Evaluates the model on one epoch, returns comprehensive metrics.
    
    Runs a forward pass in evaluation mode without gradient computations.

    Args:
        model: A PyTorch model to be evaluated.
        dataloader: A DataLoader for the validation or test dataset.
        loss_fn: Loss function for evaluation.
        device: Device to perform computations on.

    Returns:
        A dictionary of evaluation metrics for the dataset.
    """

    # Set model to evaluation mode
    model.eval()

    # Initialize accumulators for loss and accuracy
    test_loss = 0.0
    all_preds, all_targets, all_proba = [], [], []
    total_top1_acc, total_top3_acc = 0.0, 0.0

    # Disable gradient calculations for efficiency
    with torch.inference_mode():
        # Loop through DataLoader batches
        for batch, (X, y) in enumerate(dataloader):
            # Move batch data to computation device
            X, y = X.to(device), y.to(device)

            # Forward pass: compute logits
            logits = model(X)

            # Compute loss for the batch
            loss = loss_fn(logits, y)

            # Accumulate scalar loss value
            test_loss += loss.item()

            # Calculate top-k accuracies
            top1_acc, top3_acc = calculate_topk_accuracy(logits, y, topk=(1, 3))
            total_top1_acc += top1_acc.item()
            total_top3_acc += top3_acc.item()

            # Store predictions and targets
            softmax_preds = torch.softmax(logits, dim=1)
            preds = torch.argmax(softmax_preds, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(y.cpu().numpy())
            all_proba.extend(softmax_preds.detach().cpu().numpy())

    # Compute average metrics
    num_batches = len(dataloader)
    avg_loss = test_loss / num_batches
    avg_top1_acc = total_top1_acc / num_batches
    avg_top3_acc = total_top3_acc / num_batches

    # Calculate comprehensive metrics
    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    all_proba = np.array(all_proba)
    num_classes = all_proba.shape[1] if len(all_proba) > 0 else 0

    comprehensive_metrics = calculate_comprehensive_metrics(
        all_targets, all_preds, all_proba, num_classes
    )

    # Combine all metrics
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
    """
    Main training loop with Logit Standardization Knowledge Distillation.
    
    ✅ ENHANCED: Generates comprehensive outputs including confusion matrices, 
    classification reports, training curves, and detailed metrics.
    
    Trains a student model using knowledge distillation from a teacher model
    with optional logit standardization. Tracks and saves all metrics and results.

    Args:
        teacher: Pre-trained teacher model.
        student: Student model to train.
        train_dataloader: DataLoader for training data.
        test_dataloader: DataLoader for validation data.
        real_test_dataloader: DataLoader for final test data.
        optimizer: Optimizer for student model.
        loss_fn: Loss function.
        epochs: Number of training epochs.
        T: Temperature for knowledge distillation.
        soft_target_loss_weight: Weight for soft target loss.
        ce_loss_weight: Weight for hard target loss.
        device: Device for computation.
        class_names: List of class names.
        save_dir: Directory to save results.
        use_logit_standardization: Whether to use logit standardization.
    """

    # Create a dictionary to store results
    results = {
        "train_loss": [],
        "train_acc": [],
        "test_loss": [],
        "test_acc": [],
        "real_test_loss": [],
        "real_test_acc": []
    }

    # Store detailed metrics for each epoch
    train_metrics_history = []
    val_metrics_history = []

    # Start timer for total training
    start_time = timer()

    # Create progress bar for epochs
    epochs_pbar = tqdm(range(epochs), desc="Training LS-KD Student")

    # Train model for epochs
    for epoch in epochs_pbar:
        print(f"\n{'='*80}")
        print(f"Epoch {epoch+1}/{epochs}")
        print(f"{'='*80}")

        # Training step with Logit Standardization KD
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
            use_logit_standardization=use_logit_standardization
        )

        # Validation step
        test_metrics = test_step(
            model=student,
            dataloader=test_dataloader,
            loss_fn=loss_fn,
            device=device
        )

        # Real test step
        real_test_metrics = test_step(
            model=student,
            dataloader=real_test_dataloader,
            loss_fn=loss_fn,
            device=device
        )

        # Store results
        results["train_loss"].append(train_metrics["loss"])
        results["train_acc"].append(train_metrics["accuracy"])
        results["test_loss"].append(test_metrics["loss"])
        results["test_acc"].append(test_metrics["accuracy"])
        results["real_test_loss"].append(real_test_metrics["loss"])
        results["real_test_acc"].append(real_test_metrics["accuracy"])

        # Store detailed metrics
        train_metrics_history.append(train_metrics)
        val_metrics_history.append(test_metrics)

        # Print metrics
        print(f"\nTrain Loss: {train_metrics['loss']:.4f} | "
              f"Train Acc: {train_metrics['accuracy']*100:.2f}% | "
              f"Train Top-3: {train_metrics['top3_accuracy']*100:.2f}%")
        print(f"Val Loss: {test_metrics['loss']:.4f} | "
              f"Val Acc: {test_metrics['accuracy']*100:.2f}% | "
              f"Val Top-3: {test_metrics['top3_accuracy']*100:.2f}%")
        print(f"Test Loss: {real_test_metrics['loss']:.4f} | "
              f"Test Acc: {real_test_metrics['accuracy']*100:.2f}% | "
              f"Test Top-3: {real_test_metrics['top3_accuracy']*100:.2f}%")

    # Calculate total training time
    end_time = timer()
    total_training_time = end_time - start_time

    print(f"\n{'='*80}")
    print(f"Training Complete - Total Time: {format_time(total_training_time)}")
    print(f"{'='*80}\n")

    # ========================================================================
    # GENERATE COMPREHENSIVE OUTPUTS (Aligned with Efficient Logits KD)
    # ========================================================================

    print("📊 Generating Comprehensive Outputs...")
    print("="*80)

    # 1. Generate Confusion Matrix and Classification Report for Student on Real Test Set
    print("✓ Generating Real Test Confusion Matrix and Classification Report...")
    final_cm_path, y_true_test, y_pred_test = generate_confusion_matrix(
        model=student,
        dataloader=real_test_dataloader,
        class_names=class_names,
        device=device,
        name="student_ls_kd_real_test",
        save_dir=save_dir,
    )

    final_report_test, final_report_test_path = generate_classification_report(
        y_true=y_true_test,
        y_pred=y_pred_test,
        class_names=class_names,
        name="student_ls_kd_real_test",
        save_dir=save_dir,
    )
    print(f"\n{final_report_test}")

    # 2. Generate Confusion Matrix and Classification Report for Student on Train Set
    print("✓ Generating Train Confusion Matrix and Classification Report...")
    train_cm_path, y_true_train, y_pred_train = generate_confusion_matrix(
        model=student,
        dataloader=train_dataloader,
        class_names=class_names,
        device=device,
        name="student_ls_kd_train",
        save_dir=save_dir,
    )

    final_report_train, final_report_train_path = generate_classification_report(
        y_true=y_true_train,
        y_pred=y_pred_train,
        class_names=class_names,
        name="student_ls_kd_train",
        save_dir=save_dir,
    )

    # 3. Plot Training Curves (Loss and Accuracy)
    print("✓ Generating Training Curves...")
    loss_curve_path, acc_curve_path = plot_training_curves(
        train_losses=results["train_loss"],
        val_losses=results["test_loss"],
        train_accuracies=results["train_acc"],
        val_accuracies=results["test_acc"],
        save_dir=save_dir
    )

    # 4. Plot Top-1 vs Top-3 Comparison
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

    # 5. Save Training Metrics Summary
    print("✓ Saving Training Metrics Summary...")
    metrics_path = save_training_metrics(
        train_metrics_history=train_metrics_history,
        val_metrics_history=val_metrics_history,
        test_metrics=real_test_metrics,
        training_time=total_training_time,
        save_dir=save_dir
    )

    # 6. Save Detailed Metrics to JSON
    print("✓ Saving Detailed Metrics (JSON + text summary)...")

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

    # Additional copies with capitalized names for consistency with teacher
    standard_test_report_path_cap = os.path.join(save_dir, "Test_classification_report.txt")
    with open(final_report_test_path, "r") as rf_src, open(standard_test_report_path_cap, "w") as rf_dst:
        rf_dst.write(rf_src.read())

    standard_train_report_path_cap = os.path.join(save_dir, "Train_classification_report.txt")
    with open(final_report_train_path, "r") as rf_src, open(standard_train_report_path_cap, "w") as rf_dst:
        rf_dst.write(rf_src.read())

    # 7. Save Results JSON
    print("✓ Saving Results Summary...")
    results_json_path = save_results_to_json(
        results=results,
        save_dir=save_dir
    )

    # 8. Save Student Model
    print("✓ Saving Student Model...")
    save_model(
        model=student,
        target_dir=save_dir,
        model_name="student_model_ls_kd.pth"
    )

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

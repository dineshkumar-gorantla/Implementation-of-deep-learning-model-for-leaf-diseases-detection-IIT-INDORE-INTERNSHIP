import os  # filesystem paths and directories
import json  # saving results as JSON files

import torch  # core PyTorch tensors and models
import numpy as np  # array operations for metrics
import matplotlib.pyplot as plt  # plotting curves
import seaborn as sns  # nicer plots (used indirectly by utils)
from tqdm.auto import tqdm  # progress bar for epochs
from timeit import default_timer as timer  # precise timing

# Import all shared utility helpers used for metrics, plots, and saving artifacts
from utils import (
    calculate_topk_accuracy,  # top-1/top-3 accuracy in percent
    calculate_comprehensive_metrics,  # precision/recall/F1/AUC, etc.
    format_time,  # convert seconds to HH:MM:SS
    plot_training_curves,  # loss/accuracy vs epoch plots
    plot_top1_top3_comparison,  # top-1 vs top-3 accuracy plot
    generate_confusion_matrix,  # confusion matrix heatmaps
    generate_classification_report,  # per-class precision/recall/F1
    save_training_metrics,  # epoch-wise metrics text file
    save_detailed_metrics,  # summary metrics text file
    save_results_to_json,  # full results JSON
    save_model,  # checkpoint saving
    save_best_model,  # best-model checkpoint saving
)


def train_step_knowledge_distillation(
    teacher: torch.nn.Module,
    student: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    loss_fn: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    T: float,
    soft_target_loss_weight: float,
    ce_loss_weight: float,
    device: torch.device,
) -> dict:
    """One epoch of KD training, returns metrics in same format as engine.train_step."""

    # Teacher is fixed (no gradients), student is updated
    teacher.eval()
    student.train()

    # Accumulate scalar loss and metrics
    train_loss = 0.0
    all_preds, all_targets, all_proba = [], [], []
    total_top1_acc, total_top3_acc = 0.0, 0.0

    # Iterate over all mini-batches
    for X, y in dataloader:
        # Move inputs/labels to device
        X, y = X.to(device), y.to(device)

        # Forward pass through teacher (no gradients)
        with torch.no_grad():
            teacher_logits = teacher(X)

        # Forward pass through student
        student_logits = student(X)

        # Soft targets from teacher (temperature-scaled)
        soft_targets = torch.nn.functional.softmax(teacher_logits / T, dim=-1)
        soft_prob = torch.nn.functional.log_softmax(student_logits / T, dim=-1)

        # KD loss: KL divergence between teacher and student distributions, scaled by T^2
        soft_targets_loss = (
            torch.sum(soft_targets * (soft_targets.log() - soft_prob))
            / soft_prob.size(0)
            * (T**2)
        )

        # CE loss with hard ground-truth labels
        hard_targets_loss = loss_fn(student_logits, y)

        # Weighted combination of KD loss and CE loss
        loss = soft_target_loss_weight * soft_targets_loss + ce_loss_weight * hard_targets_loss

        train_loss += loss.item()

        # Standard optimizer step
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Top-1 and Top-3 accuracy (in percent) from student logits
        top1_acc, top3_acc = calculate_topk_accuracy(student_logits, y, topk=(1, 3))
        total_top1_acc += top1_acc.item()
        total_top3_acc += top3_acc.item()

        # Store predictions and softmax probabilities for comprehensive metrics
        softmax_preds = torch.softmax(student_logits, dim=1)
        preds = torch.argmax(softmax_preds, dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_targets.extend(y.cpu().numpy())
        all_proba.extend(softmax_preds.detach().cpu().numpy())

    # Average loss and accuracies over all batches
    num_batches = len(dataloader)
    avg_loss = train_loss / max(num_batches, 1)
    avg_top1_acc = total_top1_acc / max(num_batches, 1)
    avg_top3_acc = total_top3_acc / max(num_batches, 1)

    # Convert accumulated predictions to numpy for metric computation
    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    all_proba = np.array(all_proba)

    num_classes = all_proba.shape[1] if all_proba.size > 0 else 0
    comprehensive_metrics = calculate_comprehensive_metrics(
        all_targets, all_preds, all_proba, num_classes
    )

    # Match the metric dictionary format used in engine.train_step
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
    """Evaluation step, same metrics format as train_step/engine.test_step."""

    # Use eval mode and no gradients for evaluation
    model.eval()

    test_loss = 0.0
    all_preds, all_targets, all_proba = [], [], []
    total_top1_acc, total_top3_acc = 0.0, 0.0

    # Iterate through validation or test loader
    with torch.inference_mode():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            logits = model(X)
            loss = loss_fn(logits, y)
            test_loss += loss.item()

            # Top-k accuracies in percent
            top1_acc, top3_acc = calculate_topk_accuracy(logits, y, topk=(1, 3))
            total_top1_acc += top1_acc.item()
            total_top3_acc += top3_acc.item()

            # Store predictions and probabilities
            softmax_preds = torch.softmax(logits, dim=1)
            preds = torch.argmax(softmax_preds, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(y.cpu().numpy())
            all_proba.extend(softmax_preds.cpu().numpy())

    # Average over all batches
    num_batches = len(dataloader)
    avg_loss = test_loss / max(num_batches, 1)
    avg_top1_acc = total_top1_acc / max(num_batches, 1)
    avg_top3_acc = total_top3_acc / max(num_batches, 1)

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    all_proba = np.array(all_proba)

    num_classes = all_proba.shape[1] if all_proba.size > 0 else 0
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


def train_and_test_with_KD(
    teacher: torch.nn.Module,
    student: torch.nn.Module,
    train_dataloader: torch.utils.data.DataLoader,
    val_dataloader: torch.utils.data.DataLoader,
    test_dataloader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: torch.nn.Module,
    epochs: int,
    T: float,
    soft_target_loss_weight: float,
    ce_loss_weight: float,
    device: torch.device,
    class_names: list | None = None,
    save_dir: str = "student_effb0_vanillaKD_rich",
) -> dict:
    """Full KD training+evaluation with plots, reports, and JSON results."""

    # Ensure main and checkpoint directories exist
    os.makedirs(save_dir, exist_ok=True)
    checkpoint_dir = os.path.join(save_dir, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)

    # Store per-epoch metrics for train/val
    train_metrics_history, val_metrics_history = [], []
    train_losses, train_accuracies = [], []
    val_losses, val_accuracies = [], []
    train_top1_accuracies, train_top3_accuracies = [], []
    val_top1_accuracies, val_top3_accuracies = [], []

    # Track best validation loss and best validation Top-1 accuracy
    best_metrics = {"epoch": 0, "val_loss": float("inf")}
    best_top1 = 0.0

    # Move teacher and student to target device
    teacher.to(device)
    student.to(device)

    # Measure total training time
    start_train_timer = timer()

    # KD training + validation for specified number of epochs
    for epoch in tqdm(range(epochs)):
        # KD training step (student updated using teacher logits + hard labels)
        train_metrics = train_step_knowledge_distillation(
            teacher=teacher,
            student=student,
            dataloader=train_dataloader,
            loss_fn=loss_fn,
            optimizer=optimizer,
            T=T,
            soft_target_loss_weight=soft_target_loss_weight,
            ce_loss_weight=ce_loss_weight,
            device=device,
        )

        # Validation step using student only
        val_metrics = test_step(
            model=student,
            dataloader=val_dataloader,
            loss_fn=loss_fn,
            device=device,
        )

        # Save raw metrics
        train_metrics_history.append(train_metrics)
        val_metrics_history.append(val_metrics)

        # Values for plotting (convert accuracies to percent)
        train_losses.append(train_metrics["loss"])
        train_accuracies.append(train_metrics["top1_accuracy"] * 100)
        train_top1_accuracies.append(train_metrics["top1_accuracy"] * 100)
        train_top3_accuracies.append(train_metrics["top3_accuracy"] * 100)

        val_losses.append(val_metrics["loss"])
        val_accuracies.append(val_metrics["top1_accuracy"] * 100)
        val_top1_accuracies.append(val_metrics["top1_accuracy"] * 100)
        val_top3_accuracies.append(val_metrics["top3_accuracy"] * 100)

        # Human-readable log for each epoch
        print(
            f"Epoch {epoch+1}: "
            f"Train Loss: {train_metrics['loss']:.4f}, "
            f"Train Top-1: {train_metrics['top1_accuracy']*100:.2f}%, "
            f"Train Top-3: {train_metrics['top3_accuracy']*100:.2f}%, "
            f"Val Loss: {val_metrics['loss']:.4f}, "
            f"Val Top-1: {val_metrics['top1_accuracy']*100:.2f}%, "
            f"Val Top-3: {val_metrics['top3_accuracy']*100:.2f}%"
        )

        # Track best validation loss
        if val_metrics["loss"] < best_metrics["val_loss"]:
            best_metrics = {"epoch": epoch, "val_loss": val_metrics["loss"]}

        # Save best student model based on validation Top-1
        if val_metrics["top1_accuracy"] > best_top1:
            best_top1 = val_metrics["top1_accuracy"]
            save_best_model(student, save_dir, "best_student_kd.pth")
            print(
                f"New best student model saved (val_Top-1: {best_top1*100:.2f}%)"
            )

        # Save periodic checkpoints every 20 epochs
        if (epoch + 1) % 20 == 0:
            ckpt_name = f"student_epoch_{epoch+1}.pth"
            save_model(student, checkpoint_dir, ckpt_name)

    # Finish training timing
    end_train_timer = timer()
    training_time = end_train_timer - start_train_timer
    print(f"\nTotal KD training time: {format_time(training_time)}")

    # Final evaluation on test set
    start_test_timer = timer()
    test_metrics = test_step(
        model=student,
        dataloader=test_dataloader,
        loss_fn=loss_fn,
        device=device,
    )
    end_test_timer = timer()
    testing_time = end_test_timer - start_test_timer

    print(
        f"\nFinal Test Loss: {test_metrics['loss']:.4f}, "
        f"Test Top-1: {test_metrics['top1_accuracy']*100:.2f}%, "
        f"Test Top-3: {test_metrics['top3_accuracy']*100:.2f}%"
    )
    print(f"Total KD testing time: {format_time(testing_time)}")

    # Standard loss/accuracy curves
    loss_curve_path, acc_curve_path = plot_training_curves(
        train_losses=train_losses,
        val_losses=val_losses,
        train_accuracies=train_accuracies,
        val_accuracies=val_accuracies,
        save_dir=save_dir,
    )

    # Top-1 / Top-3 comparison curves
    top1_top3_path = plot_top1_top3_comparison(
        train_top1_accuracies=train_top1_accuracies,
        val_top1_accuracies=val_top1_accuracies,
        train_top3_accuracies=train_top3_accuracies,
        val_top3_accuracies=val_top3_accuracies,
        save_dir=save_dir,
    )

    # Confusion matrices and classification reports (if class names provided)
    if class_names is not None:
        # Test confusion matrix and classification report
        conf_matrix_path1, y_true1, y_pred1 = generate_confusion_matrix(
            model=student,
            dataloader=test_dataloader,
            class_names=class_names,
            device=device,
            name="Test_confusion_matrix.png",
            save_dir=save_dir,
        )

        cls_report, report_path1 = generate_classification_report(
            y_true=y_true1,
            y_pred=y_pred1,
            class_names=class_names,
            name="Test_classification_report.txt",
            save_dir=save_dir,
        )

        # Train confusion matrix and classification report
        conf_matrix_path2, y_true2, y_pred2 = generate_confusion_matrix(
            model=student,
            dataloader=train_dataloader,
            class_names=class_names,
            device=device,
            name="Train_confusion_matrix.png",
            save_dir=save_dir,
        )

        cls_report, report_path2 = generate_classification_report(
            y_true=y_true2,
            y_pred=y_pred2,
            class_names=class_names,
            name="Train_classification_report.txt",
            save_dir=save_dir,
        )

        # Also save standardized filenames in the student results folder
        standard_test_report_path = os.path.join(save_dir, "test_classification_report.txt")
        with open(report_path1, "r") as rf_src, open(standard_test_report_path, "w") as rf_dst:
            rf_dst.write(rf_src.read())

        standard_train_report_path = os.path.join(save_dir, "train_classification_report.txt")
        with open(report_path2, "r") as rf_src, open(standard_train_report_path, "w") as rf_dst:
            rf_dst.write(rf_src.read())
    else:
        # If class names are not given, skip confusion matrices/reports
        conf_matrix_path1 = conf_matrix_path2 = ""
        report_path1 = report_path2 = ""

    # Save epoch-wise and summary metrics to text files
    metrics_path = save_training_metrics(
        train_metrics_history=train_metrics_history,
        val_metrics_history=val_metrics_history,
        test_metrics=test_metrics,
        training_time=training_time,
        save_dir=save_dir,
    )

    detailed_path = save_detailed_metrics(
        train_metrics_history=train_metrics_history,
        val_metrics_history=val_metrics_history,
        test_metrics=test_metrics,
        training_time=training_time,
        save_dir=save_dir,
        train_classification_report_path=report_path2 if class_names is not None else None,
        test_classification_report_path=report_path1 if class_names is not None else None,
    )

    # Final results dictionary (JSON-serializable)
    results = {
        "train_losses": train_losses,
        "train_accuracies": train_accuracies,
        "train_top1_accuracies": train_top1_accuracies,
        "train_top3_accuracies": train_top3_accuracies,
        "val_losses": val_losses,
        "val_accuracies": val_accuracies,
        "val_top1_accuracies": val_top1_accuracies,
        "val_top3_accuracies": val_top3_accuracies,
        "best_epoch": best_metrics["epoch"],
        "best_val_loss": best_metrics["val_loss"],
        "test_loss": test_metrics["loss"],
        "test_top1_accuracy": test_metrics["top1_accuracy"] * 100,
        "test_top3_accuracy": test_metrics["top3_accuracy"] * 100,
        "training_time": training_time,
        "testing_time": testing_time,
        "plots": {
            "loss_curve": loss_curve_path,
            "accuracy_curve": acc_curve_path,
            "top1_top3_comparison": top1_top3_path,
            "Test_confusion_matrix": conf_matrix_path1,
            "Train_confusion_matrix": conf_matrix_path2,
        },
        "reports": {
            "Test_classification_report": report_path1,
            "Train_classification_report": report_path2,
            "training_metrics": metrics_path,
            "detailed_metrics": detailed_path,
        },
    }

    # Save results as JSON for later analysis
    json_path = save_results_to_json(results, save_dir)
    print(f"\nKD results saved to {json_path}")

    return results

"""Knowledge Distillation training engine for ResNet50 -> ResNet20.

This module provides KD training utilities for the Resnet50_Resnet20_KD
experiment.
"""

from pathlib import Path
from typing import Dict, List

import torch
from torch import nn
from torch.utils.data import DataLoader

import utils


def train_step_knowledge_distillation(
    teacher: nn.Module,
    student: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    T: float,
    soft_target_loss_weight: float,
    ce_loss_weight: float,
    device: torch.device,
) -> Dict[str, float]:
    """One KD training epoch for the student with rich metrics."""

    student.train()
    teacher.eval()

    total_loss = 0.0
    total_ce_loss = 0.0
    total_kd_loss = 0.0

    all_preds, all_targets, all_proba = [], [], []
    total_top1_acc, total_top3_acc = 0.0, 0.0

    for X, y in dataloader:
        X, y = X.to(device), y.to(device)

        with torch.no_grad():
            teacher_logits = teacher(X)

        student_logits = student(X)

        ce_loss = loss_fn(student_logits, y)

        log_student_soft = torch.log_softmax(student_logits / T, dim=1)
        teacher_soft = torch.softmax(teacher_logits / T, dim=1)

        kd_elementwise = torch.kl_div(
            log_student_soft,
            teacher_soft,
            reduction=0,  # NONE
        )
        kd_loss = kd_elementwise.sum(dim=1).mean() * (T * T)

        loss = ce_loss_weight * ce_loss + soft_target_loss_weight * kd_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_ce_loss += ce_loss.item()
        total_kd_loss += kd_loss.item()

        top1_acc, top3_acc = utils.calculate_topk_accuracy(
            student_logits, y, topk=(1, 3)
        )
        total_top1_acc += top1_acc.item()
        total_top3_acc += top3_acc.item()

        softmax_preds = torch.softmax(student_logits, dim=1)
        preds = torch.argmax(softmax_preds, dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_targets.extend(y.cpu().numpy())
        all_proba.extend(softmax_preds.detach().cpu().numpy())

    num_batches = len(dataloader)

    avg_loss = total_loss / max(num_batches, 1)
    avg_ce_loss = total_ce_loss / max(num_batches, 1)
    avg_kd_loss = total_kd_loss / max(num_batches, 1)
    avg_top1_acc = total_top1_acc / max(num_batches, 1)
    avg_top3_acc = total_top3_acc / max(num_batches, 1)

    import numpy as _np

    all_preds = _np.array(all_preds)
    all_targets = _np.array(all_targets)
    all_proba = _np.array(all_proba)

    num_classes = all_proba.shape[1] if all_proba.size > 0 else 0
    comprehensive_metrics = utils.calculate_comprehensive_metrics(
        all_targets, all_preds, all_proba, num_classes
    )

    metrics = {
        "loss": avg_loss,
        "ce_loss": avg_ce_loss,
        "kd_loss": avg_kd_loss,
        "accuracy": avg_top1_acc / 100.0,
        "top1_accuracy": avg_top1_acc / 100.0,
        "top3_accuracy": avg_top3_acc / 100.0,
        **comprehensive_metrics,
    }

    return metrics


def test_step(
    model: nn.Module,
    dataloader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
    class_names: List[str],
) -> Dict[str, float]:
    """Evaluate a model and compute rich metrics (loss, top-k, PR/F1, AUC)."""

    model.eval()

    test_loss = 0.0
    all_preds, all_targets, all_proba = [], [], []
    total_top1_acc, total_top3_acc = 0.0, 0.0

    with torch.inference_mode():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)

            logits = model(X)
            loss = loss_fn(logits, y)
            test_loss += loss.item()

            top1_acc, top3_acc = utils.calculate_topk_accuracy(logits, y, topk=(1, 3))
            total_top1_acc += top1_acc.item()
            total_top3_acc += top3_acc.item()

            softmax_preds = torch.softmax(logits, dim=1)
            preds = torch.argmax(softmax_preds, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(y.cpu().numpy())
            all_proba.extend(softmax_preds.cpu().numpy())

    num_batches = len(dataloader)
    avg_loss = test_loss / max(num_batches, 1)
    avg_top1_acc = total_top1_acc / max(num_batches, 1)
    avg_top3_acc = total_top3_acc / max(num_batches, 1)

    import numpy as _np

    all_preds = _np.array(all_preds)
    all_targets = _np.array(all_targets)
    all_proba = _np.array(all_proba)

    num_classes = all_proba.shape[1] if all_proba.size > 0 else 0
    comprehensive_metrics = utils.calculate_comprehensive_metrics(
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
    teacher: nn.Module,
    student: nn.Module,
    train_dataloader: DataLoader,
    val_dataloader: DataLoader,
    test_dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    epochs: int,
    T: float,
    soft_target_loss_weight: float,
    ce_loss_weight: float,
    device: torch.device,
    class_names: List[str],
    save_dir: str,
) -> Dict[str, Dict[str, float]]:
    """Full KD training and evaluation loop with rich artifact saving.

    Mirrors the other KD engines so that student2's results directory
    contains plots, confusion matrices, reports, metrics files,
    checkpoints and ``results.json``.
    """

    from timeit import default_timer as _timer
    from tqdm.auto import tqdm as _tqdm

    save_dir_path = Path(save_dir)
    save_dir_path.mkdir(parents=True, exist_ok=True)

    checkpoint_dir = save_dir_path / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    teacher.to(device)
    student.to(device)

    train_metrics_history, val_metrics_history = [], []

    train_losses, train_accuracies = [], []
    val_losses, val_accuracies = [], []
    train_top1_accuracies, train_top3_accuracies = [], []
    val_top1_accuracies, val_top3_accuracies = [], []

    best_metrics = {"epoch": 0, "val_loss": float("inf")}
    best_top1 = 0.0
    best_path = save_dir_path / "best_student_kd.pth"

    start_train_timer = _timer()

    for epoch in _tqdm(range(epochs)):
        train_metrics = train_step_knowledge_distillation(
            teacher=teacher,
            student=student,
            dataloader=train_dataloader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            T=T,
            soft_target_loss_weight=soft_target_loss_weight,
            ce_loss_weight=ce_loss_weight,
            device=device,
        )

        val_metrics = test_step(
            model=student,
            dataloader=val_dataloader,
            loss_fn=loss_fn,
            device=device,
            class_names=class_names,
        )

        train_metrics_history.append(train_metrics)
        val_metrics_history.append(val_metrics)

        train_losses.append(train_metrics["loss"])
        train_accuracies.append(train_metrics["top1_accuracy"] * 100)
        train_top1_accuracies.append(train_metrics["top1_accuracy"] * 100)
        train_top3_accuracies.append(train_metrics["top3_accuracy"] * 100)

        val_losses.append(val_metrics["loss"])
        val_accuracies.append(val_metrics["top1_accuracy"] * 100)
        val_top1_accuracies.append(val_metrics["top1_accuracy"] * 100)
        val_top3_accuracies.append(val_metrics["top3_accuracy"] * 100)

        print(
            f"Epoch {epoch+1}: "
            f"Train Loss: {train_metrics['loss']:.4f}, "
            f"Train Top-1: {train_metrics['top1_accuracy']*100:.2f}%, "
            f"Train Top-3: {train_metrics['top3_accuracy']*100:.2f}%, "
            f"Val Loss: {val_metrics['loss']:.4f}, "
            f"Val Top-1: {val_metrics['top1_accuracy']*100:.2f}%, "
            f"Val Top-3: {val_metrics['top3_accuracy']*100:.2f}%"
        )

        if val_metrics["loss"] < best_metrics["val_loss"]:
            best_metrics = {"epoch": epoch, "val_loss": val_metrics["loss"]}

        if val_metrics["top1_accuracy"] > best_top1:
            best_top1 = val_metrics["top1_accuracy"]
            utils.save_best_model(student, str(save_dir_path), "best_student_kd.pth")
            print(
                f"New best student model saved (val_Top-1: {best_top1*100:.2f}%) at {best_path}"
            )

        if (epoch + 1) % 20 == 0:
            ckpt_name = f"student_epoch_{epoch+1}.pth"
            utils.save_model(student, checkpoint_dir, ckpt_name)

    end_train_timer = _timer()
    training_time = end_train_timer - start_train_timer
    print(f"\nTotal KD training time: {utils.format_time(training_time)}")

    start_test_timer = _timer()
    test_metrics = test_step(
        model=student,
        dataloader=test_dataloader,
        loss_fn=loss_fn,
        device=device,
        class_names=class_names,
    )
    end_test_timer = _timer()
    testing_time = end_test_timer - start_test_timer

    print(
        f"\nFinal Test Loss: {test_metrics['loss']:.4f}, "
        f"Test Top-1: {test_metrics['top1_accuracy']*100:.2f}%, "
        f"Test Top-3: {test_metrics['top3_accuracy']*100:.2f}%"
    )
    print(f"Total KD testing time: {utils.format_time(testing_time)}")

    loss_curve_path, acc_curve_path = utils.plot_training_curves(
        train_losses=train_losses,
        val_losses=val_losses,
        train_accuracies=train_accuracies,
        val_accuracies=val_accuracies,
        save_dir=str(save_dir_path),
    )

    top1_top3_path = utils.plot_top1_top3_comparison(
        train_top1_accuracies=train_top1_accuracies,
        val_top1_accuracies=val_top1_accuracies,
        train_top3_accuracies=train_top3_accuracies,
        val_top3_accuracies=val_top3_accuracies,
        save_dir=str(save_dir_path),
    )

    print(f"\nLoss curves saved to {loss_curve_path}")
    print(f"Accuracy curves saved to {acc_curve_path}")
    print(f"Top-1/Top-3 comparison saved to {top1_top3_path}")

    conf_matrix_path1, y_true1, y_pred1 = utils.generate_confusion_matrix(
        model=student,
        dataloader=test_dataloader,
        class_names=class_names,
        device=device,
        name="Test_confusion_matrix.png",
        save_dir=str(save_dir_path),
    )

    print(f"\nTest confusion matrix saved to {conf_matrix_path1}")

    _, report_path1 = utils.generate_classification_report(
        y_true=y_true1,
        y_pred=y_pred1,
        class_names=class_names,
        name="Test_classification_report.txt",
        save_dir=str(save_dir_path),
    )

    print(f"\nTest Classification Report saved to {report_path1}")

    conf_matrix_path2, y_true2, y_pred2 = utils.generate_confusion_matrix(
        model=student,
        dataloader=train_dataloader,
        class_names=class_names,
        device=device,
        name="Train_confusion_matrix.png",
        save_dir=str(save_dir_path),
    )

    print(f"\nTrain confusion matrix saved to {conf_matrix_path2}")

    _, report_path2 = utils.generate_classification_report(
        y_true=y_true2,
        y_pred=y_pred2,
        class_names=class_names,
        name="Train_classification_report.txt",
        save_dir=str(save_dir_path),
    )

    print(f"\nTrain Classification Report saved to {report_path2}")

    metrics_path = utils.save_training_metrics(
        train_metrics_history=train_metrics_history,
        val_metrics_history=val_metrics_history,
        test_metrics=test_metrics,
        training_time=training_time,
        save_dir=str(save_dir_path),
    )

    print(f"\nTraining metrics saved to {metrics_path}")

    # Save standardized copies of the classification reports
    standard_test_report_path = save_dir_path / "test_classification_report.txt"
    with open(report_path1, "r") as rf_src, open(standard_test_report_path, "w") as rf_dst:
        rf_dst.write(rf_src.read())

    standard_train_report_path = save_dir_path / "train_classification_report.txt"
    with open(report_path2, "r") as rf_src, open(standard_train_report_path, "w") as rf_dst:
        rf_dst.write(rf_src.read())

    detailed_path = utils.save_detailed_metrics(
        train_metrics_history=train_metrics_history,
        val_metrics_history=val_metrics_history,
        test_metrics=test_metrics,
        training_time=training_time,
        save_dir=str(save_dir_path),
        train_classification_report_path=str(report_path2),
        test_classification_report_path=str(report_path1),
    )

    print(f"\nDetailed metrics saved to {detailed_path}")

    results = {
        "train": {
            "losses": train_losses,
            "top1_accuracies": train_top1_accuracies,
            "top3_accuracies": train_top3_accuracies,
        },
        "val": {
            "losses": val_losses,
            "top1_accuracies": val_top1_accuracies,
            "top3_accuracies": val_top3_accuracies,
            "detailed_metrics": detailed_path,
        },
        "model_path": str(best_path) if best_path.exists() else None,
    }

    json_path = utils.save_results_to_json(results, str(save_dir_path))
    print(f"\nKD results saved to {json_path}")

    return {
        "history": {
            "train_losses": train_losses,
            "val_losses": val_losses,
            "train_top1_accuracies": train_top1_accuracies,
            "train_top3_accuracies": train_top3_accuracies,
            "val_top1_accuracies": val_top1_accuracies,
            "val_top3_accuracies": val_top3_accuracies,
        },
        "test_metrics": test_metrics,
    }

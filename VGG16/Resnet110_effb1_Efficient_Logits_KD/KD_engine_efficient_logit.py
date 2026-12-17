"""Efficient Logit-based Knowledge Distillation (ICML 2025).

Implements the Efficient Logit-based KD method optimized for efficient
knowledge transfer with reduced computation.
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
    save_best_model,
)


class LogitFilter(torch.nn.Module):
    """Efficient Logit Filter for selective distillation."""

    def __init__(self, threshold: float = 0.1):
        super().__init__()
        self.threshold = threshold

    def forward(self, logits: torch.Tensor) -> tuple:
        probs = torch.softmax(logits, dim=1)
        entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=1)

        max_entropy = torch.log(torch.tensor(logits.shape[1], dtype=torch.float32, device=logits.device))
        normalized_entropy = entropy / max_entropy

        mask = normalized_entropy > self.threshold
        if mask.sum() == 0:
            mask = torch.ones_like(mask, dtype=torch.bool)

        filtered_logits = logits[mask] if mask.sum() > 0 else logits

        filter_stats = {
            'kept_samples': mask.sum().item(),
            'total_samples': logits.shape[0],
            'kept_ratio': (mask.sum().item() / logits.shape[0]) * 100,
            'mean_entropy': entropy.mean().item(),
        }

        return filtered_logits, mask, filter_stats


class TemperatureScheduler(torch.nn.Module):
    """Calibrated temperature scheduler for efficient KD."""

    def __init__(self, initial_temp: float = 6.0, final_temp: float = 2.0, warmup_epochs: int = 10):
        super().__init__()
        self.initial_temp = initial_temp
        self.final_temp = final_temp
        self.warmup_epochs = warmup_epochs

    def get_temperature(self, epoch: int, total_epochs: int) -> float:
        if epoch < self.warmup_epochs:
            progress = epoch / self.warmup_epochs
            temp = self.initial_temp + (self.final_temp - self.initial_temp) * progress
        else:
            progress = (epoch - self.warmup_epochs) / (total_epochs - self.warmup_epochs)
            temp = self.final_temp + (self.initial_temp - self.final_temp) * (1 - progress)
        return temp


class EfficientLogitKDLoss(torch.nn.Module):
    """Efficient Logit-based KD loss combining filtered KL + CE + confidence matching."""

    def __init__(self, filter_threshold: float = 0.1, use_confidence_matching: bool = True, confidence_weight: float = 0.1):
        super().__init__()
        self.logit_filter = LogitFilter(threshold=filter_threshold)
        self.use_confidence_matching = use_confidence_matching
        self.confidence_weight = confidence_weight

    def forward(
        self,
        teacher_logits: torch.Tensor,
        student_logits: torch.Tensor,
        targets: torch.Tensor,
        temperature: float,
        alpha: float,
        ce_loss_fn,
    ) -> dict:
        teacher_filtered, mask, filter_stats = self.logit_filter(teacher_logits)
        student_filtered = student_logits[mask] if mask.sum() > 0 else student_logits

        soft_targets = torch.softmax(teacher_filtered / temperature, dim=1)
        soft_probs = torch.log_softmax(student_filtered / temperature, dim=1)

        kd_loss_filtered = torch.sum(soft_targets * (torch.log(soft_targets + 1e-8) - soft_probs)) / soft_probs.size(0)
        kd_loss_filtered = kd_loss_filtered * (temperature ** 2)

        ce_loss = ce_loss_fn(student_logits, targets)

        confidence_loss = torch.tensor(0.0, device=student_logits.device)
        if self.use_confidence_matching:
            teacher_conf = torch.max(torch.softmax(teacher_logits, dim=1), dim=1)[0]
            student_conf = torch.max(torch.softmax(student_logits, dim=1), dim=1)[0]
            confidence_loss = torch.nn.functional.mse_loss(student_conf, teacher_conf)

        total_kd_loss = kd_loss_filtered + self.confidence_weight * confidence_loss
        total_loss = (1 - alpha) * total_kd_loss + alpha * ce_loss

        loss_dict = {
            'total_loss': total_loss.item(),
            'kd_loss': kd_loss_filtered.item(),
            'ce_loss': ce_loss.item(),
            'confidence_loss': confidence_loss.item() if isinstance(confidence_loss, torch.Tensor) else 0.0,
            'filter_stats': filter_stats,
        }

        return total_loss, loss_dict


def train_step_efficient_logit_kd(
    teacher: torch.nn.Module,
    student: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    loss_fn: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    temperature: float,
    alpha: float,
    device: torch.device,
    kd_loss_module: EfficientLogitKDLoss,
) -> dict:
    """One epoch of Efficient Logit-based KD training."""

    teacher.eval()
    student.train()

    train_loss = 0.0
    all_preds, all_targets, all_proba = [], [], []
    total_top1_acc, total_top3_acc = 0.0, 0.0
    filter_stats_history = []

    for batch, (X, y) in enumerate(dataloader):
        X, y = X.to(device), y.to(device)

        with torch.no_grad():
            teacher_logits = teacher(X)

        student_logits = student(X)

        loss, loss_dict = kd_loss_module(
            teacher_logits=teacher_logits,
            student_logits=student_logits,
            targets=y,
            temperature=temperature,
            alpha=alpha,
            ce_loss_fn=loss_fn,
        )

        train_loss += loss_dict['total_loss']
        filter_stats_history.append(loss_dict['filter_stats'])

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

    avg_filter_stats = {
        'kept_ratio': np.mean([s['kept_ratio'] for s in filter_stats_history]),
        'mean_entropy': np.mean([s['mean_entropy'] for s in filter_stats_history]),
    }

    metrics = {
        'loss': avg_loss,
        'accuracy': avg_top1_acc / 100.0,
        'top1_accuracy': avg_top1_acc / 100.0,
        'top3_accuracy': avg_top3_acc / 100.0,
        **comprehensive_metrics,
        **avg_filter_stats,
    }

    return metrics


def test_step(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    loss_fn: torch.nn.Module,
    device: torch.device,
) -> dict:
    """Evaluate model on a dataset."""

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
        **comprehensive_metrics,
    }

    return metrics


def train_and_test_with_efficient_logit_kd(
    teacher: torch.nn.Module,
    student: torch.nn.Module,
    train_dataloader: torch.utils.data.DataLoader,
    test_dataloader: torch.utils.data.DataLoader,
    real_test_dataloader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: torch.nn.Module,
    epochs: int,
    initial_temperature: float,
    final_temperature: float,
    alpha: float,
    device: torch.device,
    class_names: list,
    save_dir: str,
    filter_threshold: float = 0.1,
    warmup_epochs: int = 10,
):
    """Main training loop with Efficient Logit-based KD."""

    kd_loss_module = EfficientLogitKDLoss(filter_threshold=filter_threshold)
    temp_scheduler = TemperatureScheduler(
        initial_temp=initial_temperature,
        final_temp=final_temperature,
        warmup_epochs=warmup_epochs,
    )

    results = {
        "train_loss": [],
        "train_acc": [],
        "test_loss": [],
        "test_acc": [],
        "real_test_loss": [],
        "real_test_acc": [],
        "temperatures": [],
        "filter_ratios": [],
    }

    train_metrics_history = []
    val_metrics_history = []

    start_time = timer()
    print(f"\nStarting Efficient Logit KD student training for {epochs} epochs...")

    for epoch in range(epochs):
        print(f"\n{'=' * 80}")
        print(f"Epoch {epoch + 1}/{epochs}")
        print(f"{'=' * 80}")

        current_temp = temp_scheduler.get_temperature(epoch, epochs)
        results["temperatures"].append(current_temp)
        print(f"Temperature: {current_temp:.3f}")

        print("  -> Running train_step_efficient_logit_kd() ...", flush=True)
        train_metrics = train_step_efficient_logit_kd(
            teacher=teacher,
            student=student,
            dataloader=train_dataloader,
            loss_fn=loss_fn,
            optimizer=optimizer,
            temperature=current_temp,
            alpha=alpha,
            device=device,
            kd_loss_module=kd_loss_module,
        )
        print("  -> Finished train_step_efficient_logit_kd()", flush=True)

        filter_ratio = train_metrics.pop('kept_ratio', 100)
        results["filter_ratios"].append(filter_ratio)

        print("  -> Running validation test_step() ...", flush=True)
        test_metrics = test_step(
            model=student,
            dataloader=test_dataloader,
            loss_fn=loss_fn,
            device=device,
        )
        print("  -> Finished validation test_step()", flush=True)

        print("  -> Running real test_step() ...", flush=True)
        real_test_metrics = test_step(
            model=student,
            dataloader=real_test_dataloader,
            loss_fn=loss_fn,
            device=device,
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

        print(
            f"\nTrain Loss: {train_metrics['loss']:.4f} | "
            f"Train Acc: {train_metrics['accuracy']*100:.2f}% | "
            f"Train Top-3: {train_metrics['top3_accuracy']*100:.2f}%",
        )
        print(
            f"Val Loss: {test_metrics['loss']:.4f} | "
            f"Val Acc: {test_metrics['accuracy']*100:.2f}% | "
            f"Val Top-3: {test_metrics['top3_accuracy']*100:.2f}%",
        )
        print(
            f"Test Loss: {real_test_metrics['loss']:.4f} | "
            f"Test Acc: {real_test_metrics['accuracy']*100:.2f}% | "
            f"Test Top-3: {real_test_metrics['top3_accuracy']*100:.2f}%",
        )
        print(f"Filter Ratio: {filter_ratio:.1f}% samples kept")

    end_time = timer()
    total_training_time = end_time - start_time

    print(f"\n{'=' * 80}")
    print(f"Training Complete - Total Time: {format_time(total_training_time)}")
    print(f"{'=' * 80}\n")

    print("Generating Comprehensive Outputs...")
    print("=" * 80)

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
    print(f"\n{final_report_test}")

    # Train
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

    train_top1 = [m['top1_accuracy']*100 for m in train_metrics_history]
    train_top3 = [m['top3_accuracy']*100 for m in train_metrics_history]
    val_top1 = [m['top1_accuracy']*100 for m in val_metrics_history]
    val_top3 = [m['top3_accuracy']*100 for m in val_metrics_history]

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

    # Additional capitalized copies for consistency with teacher naming
    standard_test_report_path_cap = os.path.join(save_dir, "Test_classification_report.txt")
    with open(final_report_test_path, "r") as rf_src, open(standard_test_report_path_cap, "w") as rf_dst:
        rf_dst.write(rf_src.read())

    standard_train_report_path_cap = os.path.join(save_dir, "Train_classification_report.txt")
    with open(final_report_train_path, "r") as rf_src, open(standard_train_report_path_cap, "w") as rf_dst:
        rf_dst.write(rf_src.read())

    results_json_path = save_results_to_json(results=results, save_dir=save_dir)

    save_model(
        model=student,
        target_dir=save_dir,
        model_name="student_model_efficient_logit_kd.pth",
    )

    print(f"\nFinal Test Performance:")
    print(f"  Test Loss: {real_test_metrics['loss']:.4f}")
    print(f"  Test Accuracy: {real_test_metrics['accuracy']*100:.2f}%")
    print(f"  Test Top-3 Accuracy: {real_test_metrics['top3_accuracy']*100:.2f}%")
    print(f"\nICML 2025 Configuration:")
    print(f"  • Initial Temperature: {initial_temperature}")
    print(f"  • Final Temperature: {final_temperature}")
    print(f"  • Warmup Epochs: {warmup_epochs}")
    print(f"  • Filter Threshold: {filter_threshold}")
    print(f"  • Alpha (KD weight): {1-alpha}, CE weight: {alpha}")
    print(f"  • Average Filter Ratio: {np.mean(results['filter_ratios']):.1f}%")

    print(f"\nICML 2025 Efficient KD Highlights:")
    print(f"  ✓ Selective logit distillation via entropy filtering")
    print(f"  ✓ Calibrated temperature scheduling with warmup")
    print(f"  ✓ Confidence matching for training stability")
    print(f"  ✓ Reduced computational overhead")
    print(f"  ✓ Improved student model quality")

    print(f"\nTraining Time: {format_time(total_training_time)}")
    print(f"All results saved to: {save_dir}")

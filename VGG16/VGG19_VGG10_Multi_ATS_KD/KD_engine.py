"""Adaptive Temperature Knowledge Distillation (Multi-ATS KD).

This module implements samplewise, classwise, and learnable adaptive
temperature scheduling for knowledge distillation.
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


class LearnableTemperatureModule(torch.nn.Module):
    """Learnable adaptive temperature module.

    Can learn per-class temperatures or a single global temperature,
    constrained to [T_min, T_max] via a sigmoid mapping.
    """

    def __init__(
        self,
        num_classes: int | None = None,
        T_base: float = 4.0,
        T_min: float = 1.0,
        T_max: float = 20.0,
        learn_per_class: bool = True,
    ) -> None:
        super().__init__()
        self.T_base = T_base
        self.T_min = T_min
        self.T_max = T_max
        self.learn_per_class = learn_per_class

        if learn_per_class:
            if num_classes is None:
                raise ValueError("num_classes required for learn_per_class=True")
            self.num_classes = num_classes
            self.log_temps = torch.nn.Parameter(
                torch.ones(num_classes) * np.log(T_base)
            )
        else:
            self.log_temp = torch.nn.Parameter(torch.tensor([np.log(T_base)]))

    def forward(self, targets: torch.Tensor | None = None) -> torch.Tensor:
        """Return temperatures for given targets (or all if None)."""

        if self.learn_per_class:
            temps = self.T_min + (self.T_max - self.T_min) * torch.sigmoid(self.log_temps)
            if targets is not None:
                return temps[targets]
            return temps

        temp = self.T_min + (self.T_max - self.T_min) * torch.sigmoid(self.log_temp)
        return temp

    def get_temperatures_info(self) -> dict:
        """Return statistics of the learned temperatures."""

        if self.learn_per_class:
            temps = self.T_min + (self.T_max - self.T_min) * torch.sigmoid(self.log_temps)
            return {
                "mean": float(temps.mean()),
                "std": float(temps.std()),
                "min": float(temps.min()),
                "max": float(temps.max()),
                "per_class": temps.detach().cpu().numpy().tolist(),
            }

        temp = self.T_min + (self.T_max - self.T_min) * torch.sigmoid(self.log_temp)
        v = float(temp.item())
        return {"global_temp": v, "mean": v, "std": 0.0, "min": v, "max": v}


def calculate_adaptive_temperature(
    teacher_logits: torch.Tensor,
    T_base: float = 4.0,
    T_min: float = 1.0,
    T_max: float = 20.0,
    method: str = "max_logit",
) -> torch.Tensor:
    """Samplewise adaptive temperature based on teacher logits difficulty."""

    with torch.no_grad():
        if method == "max_logit":
            max_logits = torch.max(teacher_logits, dim=1)[0]
            mean_max = max_logits.mean()
            std_max = max_logits.std() + 1e-8
            z_scores = (max_logits - mean_max) / std_max
            adaptive_T = T_base * torch.exp(-0.1 * z_scores)
        elif method == "entropy":
            probs = torch.softmax(teacher_logits / T_base, dim=1)
            entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=1)
            entropy_normalized = (entropy - entropy.min()) / (
                entropy.max() - entropy.min() + 1e-8
            )
            adaptive_T = T_min + (T_max - T_min) * entropy_normalized
        elif method == "margin":
            top_vals, _ = torch.topk(teacher_logits, k=2, dim=1)
            margins = top_vals[:, 0] - top_vals[:, 1]
            margin_normalized = (margins - margins.min()) / (
                margins.max() - margins.min() + 1e-8
            )
            adaptive_T = T_max - (T_max - T_min) * margin_normalized
        else:
            raise ValueError(f"Unknown method: {method}")

        adaptive_T = torch.clamp(adaptive_T, min=T_min, max=T_max)
        return adaptive_T


def calculate_adaptive_temperature_classwise(
    teacher_logits: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
    T_base: float = 4.0,
    T_min: float = 1.0,
    T_max: float = 20.0,
    method: str = "max_logit",
) -> torch.Tensor:
    """Classwise adaptive temperatures: one temperature per class."""

    with torch.no_grad():
        temps = []
        device = teacher_logits.device

        for c in range(num_classes):
            class_mask = targets == c
            if not torch.any(class_mask):
                temps.append(torch.tensor([T_base], device=device))
                continue

            class_logits = teacher_logits[class_mask]
            n = class_logits.shape[0]

            if method == "max_logit":
                max_logits = torch.max(class_logits, dim=1)[0]
                if n == 1:
                    temp_c = torch.tensor([T_base], device=device)
                else:
                    mean_max = max_logits.mean()
                    std_max = max_logits.std() + 1e-8
                    z_scores = (max_logits - mean_max) / std_max
                    adaptive_T = T_base * torch.exp(-0.1 * z_scores.mean())
                    adaptive_T = torch.clamp(adaptive_T, min=T_min, max=T_max)
                    temp_c = torch.tensor([adaptive_T.item()], device=device)
            elif method == "entropy":
                probs = torch.softmax(class_logits / T_base, dim=1)
                entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=1)
                entropy_mean = entropy.mean()
                if entropy_mean < T_min:
                    temp_c = torch.tensor([T_min], device=device)
                elif entropy_mean > T_max:
                    temp_c = torch.tensor([T_max], device=device)
                else:
                    entropy_n = (entropy_mean - entropy.min()) / (
                        entropy.max() - entropy.min() + 1e-8
                    )
                    adaptive_T = T_min + (T_max - T_min) * entropy_n
                    adaptive_T = torch.clamp(adaptive_T, min=T_min, max=T_max)
                    temp_c = torch.tensor([adaptive_T.item()], device=device)
            elif method == "margin":
                if teacher_logits.shape[1] >= 2:
                    top_vals, _ = torch.topk(class_logits, k=2, dim=1)
                    margins = top_vals[:, 0] - top_vals[:, 1]
                    margin_mean = margins.mean()
                    if margins.max() > margins.min():
                        margin_n = (margin_mean - margins.min()) / (
                            margins.max() - margins.min() + 1e-8
                        )
                    else:
                        margin_n = torch.tensor(0.5, device=device)
                    adaptive_T = T_max - (T_max - T_min) * margin_n
                    adaptive_T = torch.clamp(adaptive_T, min=T_min, max=T_max)
                    temp_c = torch.tensor([adaptive_T.item()], device=device)
                else:
                    temp_c = torch.tensor([T_base], device=device)
            else:
                raise ValueError(f"Unknown method: {method}")

            temps.append(temp_c)

        return torch.cat(temps, dim=0)


def train_step_knowledge_distillation(
    teacher: torch.nn.Module,
    student: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    loss_fn: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    T_base: float,
    T_min: float,
    T_max: float,
    soft_target_loss_weight: float,
    ce_loss_weight: float,
    device: torch.device,
    ats_method: str = "max_logit",
    ats_granularity: str = "samplewise",
    learnable_temp_module: LearnableTemperatureModule | None = None,
    store_temps: bool = False,
) -> dict:
    """One epoch of KD training with Multi-ATS (samplewise/classwise/learnable)."""

    teacher.eval()
    student.train()

    if ats_granularity == "learnable" and learnable_temp_module is not None:
        learnable_temp_module.train()

    train_loss = 0.0
    all_preds, all_targets, all_proba = [], [], []
    total_top1_acc, total_top3_acc = 0.0, 0.0
    temp_values = [] if store_temps else None

    for X, y in dataloader:
        X, y = X.to(device), y.to(device)

        with torch.no_grad():
            teacher_logits = teacher(X)

            if ats_granularity == "samplewise":
                adaptive_T = calculate_adaptive_temperature(
                    teacher_logits,
                    T_base=T_base,
                    T_min=T_min,
                    T_max=T_max,
                    method=ats_method,
                )
            elif ats_granularity == "classwise":
                num_classes = teacher_logits.shape[1]
                adaptive_T_class = calculate_adaptive_temperature_classwise(
                    teacher_logits,
                    targets=y,
                    num_classes=num_classes,
                    T_base=T_base,
                    T_min=T_min,
                    T_max=T_max,
                    method=ats_method,
                )
            elif ats_granularity == "learnable":
                if learnable_temp_module is None:
                    raise ValueError("learnable_temp_module required for 'learnable' granularity")
                adaptive_T_learnable = learnable_temp_module(targets=y)
            else:
                raise ValueError(f"Unknown ats_granularity: {ats_granularity}")

            if store_temps:
                if ats_granularity == "samplewise":
                    temp_values.extend(adaptive_T.cpu().numpy())
                elif ats_granularity == "classwise":
                    temp_values.extend(adaptive_T_class.cpu().numpy())
                elif ats_granularity == "learnable":
                    temp_values.extend(adaptive_T_learnable.detach().cpu().numpy())

        student_logits = student(X)

        batch_size = student_logits.shape[0]
        soft_targets_loss_per_sample = torch.zeros(batch_size, device=device)

        for i in range(batch_size):
            if ats_granularity == "samplewise":
                T_i = adaptive_T[i].item()
            elif ats_granularity == "classwise":
                T_i = adaptive_T_class[y[i]].item()
            elif ats_granularity == "learnable":
                T_i = adaptive_T_learnable[i].item()

            soft_target_i = torch.softmax(teacher_logits[i] / T_i, dim=0)
            soft_prob_i = torch.log_softmax(student_logits[i] / T_i, dim=0)
            kl_loss_i = torch.sum(soft_target_i * (torch.log(soft_target_i + 1e-8) - soft_prob_i))
            soft_targets_loss_per_sample[i] = kl_loss_i * (T_i**2)

        soft_targets_loss = soft_targets_loss_per_sample.mean()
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

    if store_temps and temp_values:
        metrics["temp_mean"] = float(np.mean(temp_values))
        metrics["temp_std"] = float(np.std(temp_values))
        metrics["temp_min"] = float(np.min(temp_values))
        metrics["temp_max"] = float(np.max(temp_values))

    if ats_granularity == "learnable" and learnable_temp_module is not None:
        temp_info = learnable_temp_module.get_temperatures_info()
        metrics.update(temp_info)

    return metrics


def test_step(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    loss_fn: torch.nn.Module,
    device: torch.device,
) -> dict:
    """Standard evaluation step for a model."""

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


def train_and_test_with_KD(
    teacher: torch.nn.Module,
    student: torch.nn.Module,
    train_dataloader: torch.utils.data.DataLoader,
    test_dataloader: torch.utils.data.DataLoader,
    real_test_dataloader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: torch.nn.Module,
    epochs: int,
    T_base: float,
    T_min: float,
    T_max: float,
    soft_target_loss_weight: float,
    ce_loss_weight: float,
    device: torch.device,
    class_names: list | None = None,
    save_dir: str = "plots",
    ats_method: str = "max_logit",
    ats_granularity: str = "samplewise",
    store_temperature_history: bool = True,
    num_classes: int | None = None,
) -> dict:
    """Full KD training loop with ATS (samplewise, classwise, or learnable)."""

    os.makedirs(save_dir, exist_ok=True)
    checkpoint_dir = os.path.join(save_dir, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)

    train_metrics_history, val_metrics_history = [], []
    train_losses, train_accuracies = [], []
    val_losses, val_accuracies = [], []
    train_top1_accuracies, train_top3_accuracies = [], []
    val_top1_accuracies, val_top3_accuracies = [], []
    temperature_history = [] if store_temperature_history else None

    best_metrics = {"epoch": 0, "val_loss": float("inf")}
    best_top1 = 0.0

    teacher.to(device)
    student.to(device)

    learnable_temp_module = None
    if ats_granularity == "learnable":
        if num_classes is None:
            num_classes = len(class_names) if class_names else 10
        learnable_temp_module = LearnableTemperatureModule(
            num_classes=num_classes,
            T_base=T_base,
            T_min=T_min,
            T_max=T_max,
            learn_per_class=True,
        ).to(device)
        optimizer.add_param_group({"params": learnable_temp_module.parameters()})

    start_train_timer = timer()

    for epoch in tqdm(range(epochs)):
        train_metrics = train_step_knowledge_distillation(
            teacher=teacher,
            student=student,
            dataloader=train_dataloader,
            loss_fn=loss_fn,
            optimizer=optimizer,
            T_base=T_base,
            T_min=T_min,
            T_max=T_max,
            soft_target_loss_weight=soft_target_loss_weight,
            ce_loss_weight=ce_loss_weight,
            device=device,
            ats_method=ats_method,
            ats_granularity=ats_granularity,
            learnable_temp_module=learnable_temp_module,
            store_temps=store_temperature_history,
        )

        if store_temperature_history and "temp_mean" in train_metrics:
            temperature_history.append(
                {
                    "epoch": int(epoch),
                    "temp_mean": float(train_metrics["temp_mean"]),
                    "temp_std": float(train_metrics["temp_std"]),
                    "temp_min": float(train_metrics["temp_min"]),
                    "temp_max": float(train_metrics["temp_max"]),
                }
            )
        elif store_temperature_history and ats_granularity == "learnable" and "per_class" in train_metrics:
            temperature_history.append(
                {
                    "epoch": int(epoch),
                    "per_class_temps": train_metrics["per_class"],
                    "temp_mean": float(train_metrics["mean"]),
                    "temp_std": float(train_metrics["std"]),
                    "temp_min": float(train_metrics["min"]),
                    "temp_max": float(train_metrics["max"]),
                }
            )

        val_metrics = test_step(
            model=student,
            dataloader=test_dataloader,
            loss_fn=loss_fn,
            device=device,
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
            f"Val Loss: {val_metrics['loss']:.4f}, "
            f"Val Top-1: {val_metrics['top1_accuracy']*100:.2f}%",
        )

        if "temp_mean" in train_metrics:
            print(
                f"  Temps - Mean: {train_metrics['temp_mean']:.3f}, "
                f"Std: {train_metrics['temp_std']:.3f}, "
                f"Range: [{train_metrics['temp_min']:.3f}, {train_metrics['temp_max']:.3f}]",
            )

        if val_metrics["loss"] < best_metrics["val_loss"]:
            best_metrics = {"epoch": epoch, "val_loss": val_metrics["loss"]}

        if val_metrics["top1_accuracy"] > best_top1:
            best_top1 = val_metrics["top1_accuracy"]
            save_best_model(student, save_dir, "best_model.pth")
            if learnable_temp_module is not None:
                torch.save(
                    learnable_temp_module.state_dict(),
                    os.path.join(save_dir, "best_temp_module.pth"),
                )

        if (epoch + 1) % 20 == 0:
            ckpt_name = f"student_epoch_{epoch+1}.pth"
            save_model(student, checkpoint_dir, ckpt_name)

    end_train_timer = timer()
    training_time = end_train_timer - start_train_timer

    print(f"\nTotal training time: {format_time(training_time)}")

    start_test_timer = timer()

    test_metrics = test_step(
        model=student,
        dataloader=real_test_dataloader,
        loss_fn=loss_fn,
        device=device,
    )

    print(
        f"\nFinal Test Loss: {test_metrics['loss']:.4f}, "
        f"Test Top-1: {test_metrics['top1_accuracy']*100:.2f}%, "
        f"Test Top-3: {test_metrics['top3_accuracy']*100:.2f}%",
    )

    end_test_timer = timer()
    testing_time = end_test_timer - start_test_timer

    print(f"Total testing time: {format_time(testing_time)}")

    loss_curve_path, acc_curve_path = plot_training_curves(
        train_losses=train_losses,
        val_losses=val_losses,
        train_accuracies=train_accuracies,
        val_accuracies=val_accuracies,
        save_dir=save_dir,
    )

    top1_top3_path = plot_top1_top3_comparison(
        train_top1_accuracies=train_top1_accuracies,
        val_top1_accuracies=val_top1_accuracies,
        train_top3_accuracies=train_top3_accuracies,
        val_top3_accuracies=val_top3_accuracies,
        save_dir=save_dir,
    )

    print(f"\nLoss curves saved to {loss_curve_path}")
    print(f"Accuracy curves saved to {acc_curve_path}")
    print(f"Top-1/Top-3 comparison saved to {top1_top3_path}")

    conf_matrix_path1, y_true1, y_pred1 = generate_confusion_matrix(
        model=student,
        dataloader=real_test_dataloader,
        class_names=class_names,
        device=device,
        name="Test_confusion_matrix.png",
        save_dir=save_dir,
    )

    print(f"\nTest confusion matrix saved to {conf_matrix_path1}")

    _, report_path1 = generate_classification_report(
        y_true=y_true1,
        y_pred=y_pred1,
        class_names=class_names,
        name="Test_classification_report.txt",
        save_dir=save_dir,
    )

    conf_matrix_path2, y_true2, y_pred2 = generate_confusion_matrix(
        model=student,
        dataloader=train_dataloader,
        class_names=class_names,
        device=device,
        name="Train_confusion_matrix.png",
        save_dir=save_dir,
    )

    print(f"\nTrain confusion matrix saved to {conf_matrix_path2}")

    _, report_path2 = generate_classification_report(
        y_true=y_true2,
        y_pred=y_pred2,
        class_names=class_names,
        name="Train_classification_report.txt",
        save_dir=save_dir,
    )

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
    )

    results = {
        "train_losses": train_losses,
        "train_accuracies": train_accuracies,
        "train_top1_accuracies": train_top1_accuracies,
        "train_top3_accuracies": train_top3_accuracies,
        "val_losses": val_losses,
        "val_accuracies": val_accuracies,
        "val_top1_accuracies": val_top1_accuracies,
        "val_top3_accuracies": val_top3_accuracies,
        "test_loss": test_metrics["loss"],
        "test_top1_accuracy": test_metrics["top1_accuracy"] * 100,
        "test_top3_accuracy": test_metrics["top3_accuracy"] * 100,
        "training_time": training_time,
        "best_epoch": best_metrics["epoch"],
        "best_val_loss": best_metrics["val_loss"],
    }

    loss_curve_and_reports = {
        "loss_curve": loss_curve_path,
        "accuracy_curve": acc_curve_path,
        "top1_top3_comparison": top1_top3_path,
        "Test_confusion_matrix": conf_matrix_path1,
        "Train_confusion_matrix": conf_matrix_path2,
        "Test_classification_report": report_path1,
        "Train_classification_report": report_path2,
        "training_metrics": metrics_path,
        "detailed_metrics": detailed_path,
    }

    results.update(loss_curve_and_reports)

    results_json_path = save_results_to_json(results, save_dir)
    print(f"\nResults saved to {results_json_path}")

    if temperature_history is not None:
        with open(os.path.join(save_dir, "temperature_history.json"), "w") as f:
            json.dump(temperature_history, f, indent=4)

    return results


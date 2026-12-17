"""Multi-ATS KD experiment: VGG19 (teacher) -> VGG10 (student).

Phases:
- Phase 1: Train VGG19 teacher
- Phase 2: Train VGG10 student with Samplewise ATS KD
- Phase 3: Train VGG10 student with Classwise ATS KD
- Phase 4: Train VGG10 student with Learnable ATS KD
- Phase 5: Compare all students and save reports
"""

import os
import json
import torch
import numpy as np
import pandas as pd
import data_setup
import engine
import KD_engine
import model_builder
import utils
from pathlib import Path
from torchvision import transforms
from timeit import default_timer as timer
from torchvision.transforms import TrivialAugmentWide

# ============================================================================
# DIRECTORIES
# ============================================================================

SAVE_DIR = Path("VGG19_VGG10_Multi_ATS_KD") / "Results"
SAVE_DIR.mkdir(parents=True, exist_ok=True)

TEACHER_DIR = SAVE_DIR / "teacher"
STUDENT1_DIR = SAVE_DIR / "student_samplewise_ATS"
STUDENT2_DIR = SAVE_DIR / "student_classwise_ATS"
STUDENT3_DIR = SAVE_DIR / "student_learnable_ATS"

RESULTS_DIR = SAVE_DIR / "results_comparison"
COMPARISON_DIR = SAVE_DIR / "comparison_report"

for d in [TEACHER_DIR, STUDENT1_DIR, STUDENT2_DIR, STUDENT3_DIR, RESULTS_DIR, COMPARISON_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ============================================================================
# HYPERPARAMETERS
# ============================================================================

TEACHER_EPOCHS = 5
STUDENT_EPOCHS = 5
BATCH_SIZE = 32
STUDENT_LR = 1e-4
TEACHER_LR = 1e-4
N_CHANNELS = 3

T_BASE = 5.0
T_MIN = 1.0
T_MAX = 15.0
ATS_METHOD = "max_logit"
STORE_TEMPERATURE_HISTORY = True
ALPHA = 0.75  # CE weight, KD weight = 1-ALPHA

train_dir = r"C:\Users\dines\Downloads\VGG16\VGG16\PV_GrapeDataset_Splitted\train"
test_dir = r"C:\Users\dines\Downloads\VGG16\VGG16\PV_GrapeDataset_Splitted\val"
real_test_dir = r"C:\Users\dines\Downloads\VGG16\VGG16\PV_GrapeDataset_Splitted\test"


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        TrivialAugmentWide(num_magnitude_bins=31),
        transforms.ToTensor(),
    ])

    train_dataloader, test_dataloader, real_test_dataloader, class_names = data_setup.create_dataloaders(
        train_dir=train_dir,
        test_dir=test_dir,
        real_test_dir=real_test_dir,
        transform=transform,
        batch_size=BATCH_SIZE,
    )

    # ============================================================================
    # PHASE 1: TEACHER TRAINING (VGG19)
    # ============================================================================

    Teacher = model_builder.build_vgg19_teacher(num_classes=len(class_names), dropout=0.5).to(device)

    loss_fn_teacher = torch.nn.CrossEntropyLoss()
    optimizer_teacher = torch.optim.Adam(Teacher.parameters(), lr=TEACHER_LR)

    teacher_start = timer()

    engine.train_and_test(
        model=Teacher,
        train_dataloader=train_dataloader,
        test_dataloader=test_dataloader,
        real_test_dataloader=real_test_dataloader,
        optimizer=optimizer_teacher,
        loss_fn=loss_fn_teacher,
        epochs=TEACHER_EPOCHS,
        device=device,
        class_names=class_names,
        save_dir=str(TEACHER_DIR),
    )

    teacher_end = timer()
    teacher_time = teacher_end - teacher_start

    utils.save_model_summary(
        Teacher,
        input_size=[BATCH_SIZE, N_CHANNELS, 224, 224],
        file_path=TEACHER_DIR / "model_summary_teacher.txt",
        use_torchinfo=True,
        device=device,
    )

    utils.save_model_statistics(
        model=Teacher,
        save_dir=TEACHER_DIR,
        name="Model_Statistics.txt",
        input_size=(N_CHANNELS, 224, 224),
        device=device,
    )

    utils.save_model(
        model=Teacher,
        target_dir=TEACHER_DIR,
        model_name="Teacher_model.pth",
    )

    # ============================================================================
    # PHASE 2: STUDENT SAMPLEWISE ATS (VGG10)
    # ============================================================================

    student1 = model_builder.build_vgg10_student(num_classes=len(class_names), dropout=0.5).to(device)
    loss_fn_student = torch.nn.CrossEntropyLoss()
    optimizer1 = torch.optim.Adam(student1.parameters(), lr=STUDENT_LR)

    student1_start = timer()

    results1 = KD_engine.train_and_test_with_KD(
        teacher=Teacher,
        student=student1,
        train_dataloader=train_dataloader,
        test_dataloader=test_dataloader,
        real_test_dataloader=real_test_dataloader,
        optimizer=optimizer1,
        loss_fn=loss_fn_student,
        epochs=STUDENT_EPOCHS,
        T_base=T_BASE,
        T_min=T_MIN,
        T_max=T_MAX,
        soft_target_loss_weight=1-ALPHA,
        ce_loss_weight=ALPHA,
        device=device,
        class_names=class_names,
        save_dir=str(STUDENT1_DIR),
        ats_method=ATS_METHOD,
        ats_granularity="samplewise",
        store_temperature_history=STORE_TEMPERATURE_HISTORY,
        num_classes=len(class_names),
    )

    student1_end = timer()
    student1_time = student1_end - student1_start

    utils.save_model_summary(
        student1,
        input_size=[BATCH_SIZE, N_CHANNELS, 224, 224],
        file_path=STUDENT1_DIR / "model_summary_student_samplewise.txt",
        use_torchinfo=True,
        device=device,
    )

    utils.save_model_statistics(
        model=student1,
        save_dir=STUDENT1_DIR,
        name="Model_Statistics.txt",
        input_size=(N_CHANNELS, 224, 224),
        device=device,
    )

    utils.save_model(
        model=student1,
        target_dir=STUDENT1_DIR,
        model_name="student_samplewise.pth",
    )

    # ============================================================================
    # PHASE 3: STUDENT CLASSWISE ATS (VGG10)
    # ============================================================================

    student2 = model_builder.build_vgg10_student(num_classes=len(class_names), dropout=0.5).to(device)
    optimizer2 = torch.optim.Adam(student2.parameters(), lr=STUDENT_LR)

    student2_start = timer()

    results2 = KD_engine.train_and_test_with_KD(
        teacher=Teacher,
        student=student2,
        train_dataloader=train_dataloader,
        test_dataloader=test_dataloader,
        real_test_dataloader=real_test_dataloader,
        optimizer=optimizer2,
        loss_fn=loss_fn_student,
        epochs=STUDENT_EPOCHS,
        T_base=T_BASE,
        T_min=T_MIN,
        T_max=T_MAX,
        soft_target_loss_weight=1-ALPHA,
        ce_loss_weight=ALPHA,
        device=device,
        class_names=class_names,
        save_dir=str(STUDENT2_DIR),
        ats_method=ATS_METHOD,
        ats_granularity="classwise",
        store_temperature_history=STORE_TEMPERATURE_HISTORY,
        num_classes=len(class_names),
    )

    student2_end = timer()
    student2_time = student2_end - student2_start

    utils.save_model_summary(
        student2,
        input_size=[BATCH_SIZE, N_CHANNELS, 224, 224],
        file_path=STUDENT2_DIR / "model_summary_student_classwise.txt",
        use_torchinfo=True,
        device=device,
    )

    utils.save_model_statistics(
        model=student2,
        save_dir=STUDENT2_DIR,
        name="Model_Statistics.txt",
        input_size=(N_CHANNELS, 224, 224),
        device=device,
    )

    utils.save_model(
        model=student2,
        target_dir=STUDENT2_DIR,
        model_name="student_classwise.pth",
    )

    # ============================================================================
    # PHASE 4: STUDENT LEARNABLE ATS (VGG10)
    # ============================================================================

    student3 = model_builder.build_vgg10_student(num_classes=len(class_names), dropout=0.5).to(device)
    optimizer3 = torch.optim.Adam(student3.parameters(), lr=STUDENT_LR)

    student3_start = timer()

    results3 = KD_engine.train_and_test_with_KD(
        teacher=Teacher,
        student=student3,
        train_dataloader=train_dataloader,
        test_dataloader=test_dataloader,
        real_test_dataloader=real_test_dataloader,
        optimizer=optimizer3,
        loss_fn=loss_fn_student,
        epochs=STUDENT_EPOCHS,
        T_base=T_BASE,
        T_min=T_MIN,
        T_max=T_MAX,
        soft_target_loss_weight=1-ALPHA,
        ce_loss_weight=ALPHA,
        device=device,
        class_names=class_names,
        save_dir=str(STUDENT3_DIR),
        ats_method="learnable",
        ats_granularity="learnable",
        store_temperature_history=STORE_TEMPERATURE_HISTORY,
        num_classes=len(class_names),
    )

    student3_end = timer()
    student3_time = student3_end - student3_start

    utils.save_model_summary(
        student3,
        input_size=[BATCH_SIZE, N_CHANNELS, 224, 224],
        file_path=STUDENT3_DIR / "model_summary_student_learnable.txt",
        use_torchinfo=True,
        device=device,
    )

    utils.save_model_statistics(
        model=student3,
        save_dir=STUDENT3_DIR,
        name="Model_Statistics.txt",
        input_size=(N_CHANNELS, 224, 224),
        device=device,
    )

    utils.save_model(
        model=student3,
        target_dir=STUDENT3_DIR,
        model_name="student_learnable.pth",
    )

    # ============================================================================
    # PHASE 5: COMPARISON AND REPORT
    # ============================================================================

    comparison_rows = []

    comparison_rows.append({
        "model": "Teacher_VGG19",
        "type": "teacher",
        "train_time_sec": teacher_time,
    })
    comparison_rows.append({
        "model": "Student_VGG10_samplewise_ATS",
        "type": "student_samplewise",
        "train_time_sec": student1_time,
        "test_top1": results1["test_top1_accuracy"],
        "test_top3": results1["test_top3_accuracy"],
    })
    comparison_rows.append({
        "model": "Student_VGG10_classwise_ATS",
        "type": "student_classwise",
        "train_time_sec": student2_time,
        "test_top1": results2["test_top1_accuracy"],
        "test_top3": results2["test_top3_accuracy"],
    })
    comparison_rows.append({
        "model": "Student_VGG10_learnable_ATS",
        "type": "student_learnable",
        "train_time_sec": student3_time,
        "test_top1": results3["test_top1_accuracy"],
        "test_top3": results3["test_top3_accuracy"],
    })

    comparison_df = pd.DataFrame(comparison_rows)
    comparison_csv_path = RESULTS_DIR / "vgg19_vgg10_ats_comparison_results.csv"
    comparison_df.to_csv(comparison_csv_path, index=False)

    # Save detailed JSON report
    report = {
        "teacher_time_sec": teacher_time,
        "student_samplewise_time_sec": student1_time,
        "student_classwise_time_sec": student2_time,
        "student_learnable_time_sec": student3_time,
        "samplewise_results": results1,
        "classwise_results": results2,
        "learnable_results": results3,
    }

    report_path = COMPARISON_DIR / "vgg19_vgg10_ats_comparison_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=4)

    print("\n" + "=" * 80)
    print("ATS KD Experiment Summary - VGG19 -> VGG10")
    print("=" * 80)
    print(f"Teacher training time: {teacher_time:.2f} seconds")
    print(f"Student samplewise ATS training time: {student1_time:.2f} seconds")
    print(f"Student classwise ATS training time: {student2_time:.2f} seconds")
    print(f"Student learnable ATS training time: {student3_time:.2f} seconds")
    print(f"Comparison CSV saved to: {comparison_csv_path}")
    print(f"Detailed report saved to: {report_path}")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()

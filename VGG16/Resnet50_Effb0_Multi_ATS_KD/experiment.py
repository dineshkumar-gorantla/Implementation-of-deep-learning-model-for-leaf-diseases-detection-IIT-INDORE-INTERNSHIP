"""Multi-Granularity ATS KD experiment for ResNet50 (teacher) and EfficientNet-B0 (student).

Phases:
1. Train ResNet50 teacher
2. Train student1 with samplewise ATS
3. Train student2 with classwise ATS
4. Train student3 with learnable per-class ATS
5. Generate comparison report
"""

import os
import json
import torch
import numpy as np
import pandas as pd
import data_setup, engine, KD_engine, model_builder, utils
from pathlib import Path
from torchvision import transforms
from timeit import default_timer as timer
from torchvision.transforms import TrivialAugmentWide


def main():
    # ============================================================================
    # SETUP DIRECTORIES
    # ============================================================================

    SAVE_DIR = Path("Resnet50_Effb0_Multi_ATS_KD") / "Results"
    SAVE_DIR.mkdir(parents=True, exist_ok=True)

    TEACHER_DIR = SAVE_DIR / "teacher"
    STUDENT1_DIR = SAVE_DIR / "student1_samplewise_ATS"
    STUDENT2_DIR = SAVE_DIR / "student2_classwise_ATS"
    STUDENT3_DIR = SAVE_DIR / "student3_learnable_ATS"
    RESULTS_DIR = SAVE_DIR / "results_comparison"
    COMPARISON_DIR = SAVE_DIR / "comparison_report"

    for dir_path in [TEACHER_DIR, STUDENT1_DIR, STUDENT2_DIR, STUDENT3_DIR, RESULTS_DIR, COMPARISON_DIR]:
        dir_path.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 100)
    print("EXPERIMENT SETUP (ResNet50 -> EfficientNet-B0, Multi-ATS)")
    print("=" * 100)
    print(f"Results will be saved to: {SAVE_DIR}\n")


    # ============================================================================
    # HYPERPARAMETERS
    # ============================================================================

    TEACHER_EPOCHS = 5
    STUDENT_EPOCHS = 5
    BATCH_SIZE = 32
    STUDENT_LR = 0.0001
    TEACHER_LR = 0.0001
    N_CHANNELS = 3

    T_BASE = 5.0
    T_MIN = 1.0
    T_MAX = 15.0
    ATS_METHOD = "max_logit"
    STORE_TEMPERATURE_HISTORY = True
    ALPHA = 0.75

    train_dir = r"C:\Users\dines\Downloads\VGG16\VGG16\PV_GrapeDataset_Splitted\train"
    test_dir = r"C:\Users\dines\Downloads\VGG16\VGG16\PV_GrapeDataset_Splitted\val"
    real_test_dir = r"C:\Users\dines\Downloads\VGG16\VGG16\PV_GrapeDataset_Splitted\test"

    device = "cuda" if torch.cuda.is_available() else "cpu"


    data_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        TrivialAugmentWide(num_magnitude_bins=31),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    train_dataloader, test_dataloader, real_test_dataloader, class_names = data_setup.create_dataloaders(
        train_dir=train_dir,
        test_dir=test_dir,
        real_test_dir=real_test_dir,
        transform=data_transform,
        batch_size=BATCH_SIZE,
    )

    print("Dataset loaded:")
    print(f" - Number of classes: {len(class_names)}")
    print(f" - Training samples: {len(train_dataloader.dataset)}")
    print(f" - Validation samples: {len(test_dataloader.dataset)}")
    print(f" - Test samples: {len(real_test_dataloader.dataset)}\n")

    all_results = {}
    experiment_start = timer()


# ============================================================================
# PHASE 1: TRAIN TEACHER MODEL (ResNet50)
# ============================================================================

    print("\n" + "=" * 100)
    print("PHASE 1: TRAINING TEACHER MODEL (ResNet50)")
    print("=" * 100 + "\n")

    Teacher = model_builder.build_resnet50_teacher(num_classes=len(class_names), dropout=0.5).to(device)

    loss_fn_teacher = torch.nn.CrossEntropyLoss()
    optimizer_teacher = torch.optim.Adam(Teacher.parameters(), lr=TEACHER_LR)

    teacher_start = timer()

    engine.train_and_test(
        model=Teacher,
        train_dataloader=train_dataloader,
        test_dataloader=test_dataloader,
        real_test_dataloader=real_test_dataloader,
        loss_fn=loss_fn_teacher,
        optimizer=optimizer_teacher,
        epochs=TEACHER_EPOCHS,
        device=device,
        class_names=class_names,
        save_dir=str(TEACHER_DIR),
    )

    teacher_end = timer()
    teacher_time = teacher_end - teacher_start

    print(f"\nTeacher training completed in {utils.format_time(teacher_time)}")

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

    all_results['Teacher'] = {
        'training_time': teacher_time,
        'save_dir': str(TEACHER_DIR),
    }


# ============================================================================
# PHASE 2: STUDENT1 WITH SAMPLEWISE ATS
# ============================================================================

    print("\n" + "=" * 100)
    print("PHASE 2: TRAINING STUDENT1 WITH SAMPLEWISE ATS-KD")
    print("=" * 100 + "\n")

    print("Configuration:")
    print(f" - Granularity: SAMPLEWISE")
    print(f" - Method: {ATS_METHOD}")
    print(f" - T_BASE: {T_BASE}, T_MIN: {T_MIN}, T_MAX: {T_MAX}\n")

    student1 = model_builder.build_efficientnet_b0_student(num_classes=len(class_names), dropout=0.5).to(device)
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
        soft_target_loss_weight=1 - ALPHA,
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

    print(f"\nStudent1 (Samplewise ATS) training completed in {utils.format_time(student1_time)}")

    utils.save_model_summary(
        student1,
        input_size=[BATCH_SIZE, N_CHANNELS, 224, 224],
        file_path=STUDENT1_DIR / "model_summary_student1.txt",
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
        model_name="student1_samplewise.pth",
    )

    all_results['Student1_Samplewise'] = {
        'test_top1_accuracy': results1['test_top1_accuracy'],
        'test_top3_accuracy': results1['test_top3_accuracy'],
        'test_loss': results1['test_loss'],
        'training_time': student1_time,
        'ats_granularity': 'samplewise',
        'ats_method': ATS_METHOD,
        'save_dir': str(STUDENT1_DIR),
        'best_epoch': results1['best_epoch'],
        'best_val_loss': results1['best_val_loss'],
    }


# ============================================================================
# PHASE 3: STUDENT2 WITH CLASSWISE ATS
# ============================================================================

    print("\n" + "=" * 100)
    print("PHASE 3: TRAINING STUDENT2 WITH CLASSWISE ATS-KD")
    print("=" * 100 + "\n")

    print("Configuration:")
    print(f" - Granularity: CLASSWISE")
    print(f" - Method: {ATS_METHOD}")
    print(f" - T_BASE: {T_BASE}, T_MIN: {T_MIN}, T_MAX: {T_MAX}\n")

    student2 = model_builder.build_efficientnet_b0_student(num_classes=len(class_names), dropout=0.5).to(device)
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
        soft_target_loss_weight=1 - ALPHA,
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

    print(f"\nStudent2 (Classwise ATS) training completed in {utils.format_time(student2_time)}")

    utils.save_model_summary(
        student2,
        input_size=[BATCH_SIZE, N_CHANNELS, 224, 224],
        file_path=STUDENT2_DIR / "model_summary_student2.txt",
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
        model_name="student2_classwise.pth",
    )

    all_results['Student2_Classwise'] = {
        'test_top1_accuracy': results2['test_top1_accuracy'],
        'test_top3_accuracy': results2['test_top3_accuracy'],
        'test_loss': results2['test_loss'],
        'training_time': student2_time,
        'ats_granularity': 'classwise',
        'ats_method': ATS_METHOD,
        'save_dir': str(STUDENT2_DIR),
        'best_epoch': results2['best_epoch'],
        'best_val_loss': results2['best_val_loss'],
    }


# ============================================================================
# PHASE 4: STUDENT3 WITH LEARNABLE ATS
# ============================================================================

    print("\n" + "=" * 100)
    print("PHASE 4: TRAINING STUDENT3 WITH LEARNABLE ATS-KD")
    print("=" * 100 + "\n")

    print("Configuration:")
    print(" - Granularity: LEARNABLE")
    print(" - Method: Per-class learnable temperatures")
    print(f" - T_BASE: {T_BASE}, T_MIN: {T_MIN}, T_MAX: {T_MAX}\n")

    student3 = model_builder.build_efficientnet_b0_student(num_classes=len(class_names), dropout=0.5).to(device)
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
        soft_target_loss_weight=1 - ALPHA,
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

    print(f"\nStudent3 (Learnable ATS) training completed in {utils.format_time(student3_time)}")

    utils.save_model_summary(
        student3,
        input_size=[BATCH_SIZE, N_CHANNELS, 224, 224],
        file_path=STUDENT3_DIR / "model_summary_student3.txt",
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
        model_name="student3_learnable.pth",
    )

    all_results['Student3_Learnable'] = {
        'test_top1_accuracy': results3['test_top1_accuracy'],
        'test_top3_accuracy': results3['test_top3_accuracy'],
        'test_loss': results3['test_loss'],
        'training_time': student3_time,
        'ats_granularity': 'learnable',
        'ats_method': 'learnable_per_class',
        'save_dir': str(STUDENT3_DIR),
        'best_epoch': results3['best_epoch'],
        'best_val_loss': results3['best_val_loss'],
    }


# ============================================================================
# PHASE 5: COMPARISON REPORT
# ============================================================================

    print("\n" + "=" * 100)
    print("PHASE 5: GENERATING COMPARISON REPORT")
    print("=" * 100 + "\n")

    comparison_data = {
        'Model': [
            'Teacher (Baseline)',
            'Student1 (Samplewise ATS)',
            'Student2 (Classwise ATS)',
            'Student3 (Learnable ATS)',
        ],
        'Test Top-1 Accuracy (%)': [
            '-',
            f"{results1['test_top1_accuracy']:.2f}",
            f"{results2['test_top1_accuracy']:.2f}",
            f"{results3['test_top1_accuracy']:.2f}",
        ],
        'Test Top-3 Accuracy (%)': [
            '-',
            f"{results1['test_top3_accuracy']:.2f}",
            f"{results2['test_top3_accuracy']:.2f}",
            f"{results3['test_top3_accuracy']:.2f}",
        ],
        'Test Loss': [
            '-',
            f"{results1['test_loss']:.4f}",
            f"{results2['test_loss']:.4f}",
            f"{results3['test_loss']:.4f}",
        ],
        'Training Time (s)': [
            f"{teacher_time:.2f}",
            f"{student1_time:.2f}",
            f"{student2_time:.2f}",
            f"{student3_time:.2f}",
        ],
        'Best Epoch': [
            '-',
            f"{results1['best_epoch']}",
            f"{results2['best_epoch']}",
            f"{results3['best_epoch']}",
        ],
        'Best Val Loss': [
            '-',
            f"{results1['best_val_loss']:.4f}",
            f"{results2['best_val_loss']:.4f}",
            f"{results3['best_val_loss']:.4f}",
        ],
    }

    comparison_df = pd.DataFrame(comparison_data)

    print("\nCOMPARISON TABLE:")
    print(comparison_df.to_string(index=False))

    csv_path = COMPARISON_DIR / "model_comparison.csv"
    comparison_df.to_csv(csv_path, index=False)
    print(f"\nComparison table saved to {csv_path}")

    print("\n" + "=" * 50)
    print("ACCURACY COMPARISON")
    print("=" * 50)

    top1_accs = [
        results1['test_top1_accuracy'],
        results2['test_top1_accuracy'],
        results3['test_top1_accuracy'],
    ]

    best_student_idx = int(np.argmax(top1_accs))
    best_student_name = ['Samplewise', 'Classwise', 'Learnable'][best_student_idx]
    best_accuracy = top1_accs[best_student_idx]

    print(f"\nBest Performing Student: {best_student_name} ATS")
    print(f"Best Test Top-1 Accuracy: {best_accuracy:.2f}%")
    print(f"Improvement over Samplewise: {best_accuracy - results1['test_top1_accuracy']:.2f}%")
    print(f"Improvement over Classwise: {best_accuracy - results2['test_top1_accuracy']:.2f}%")
    print(f"Improvement over Learnable: {best_accuracy - results3['test_top1_accuracy']:.2f}%")

    print("\n" + "=" * 50)
    print("TRAINING EFFICIENCY COMPARISON")
    print("=" * 50)

    print(f"\nStudent1 (Samplewise ATS): {student1_time:.2f}s")
    print(f"Student2 (Classwise ATS):  {student2_time:.2f}s")
    print(f"Student3 (Learnable ATS):  {student3_time:.2f}s")

    fastest_idx = int(np.argmin([student1_time, student2_time, student3_time]))
    fastest_name = ['Samplewise', 'Classwise', 'Learnable'][fastest_idx]
    print(f"\nFastest: {fastest_name} ATS")

    print("\n" + "=" * 50)
    print("SAVING DETAILED RESULTS")
    print("=" * 50 + "\n")

    complete_results = {
        'experiment_name': 'Resnet50_Effb0_Multi_ATS_KD',
        'configuration': {
            'teacher_epochs': TEACHER_EPOCHS,
            'student_epochs': STUDENT_EPOCHS,
            'batch_size': BATCH_SIZE,
            'teacher_lr': TEACHER_LR,
            'student_lr': STUDENT_LR,
            'T_base': T_BASE,
            'T_min': T_MIN,
            'T_max': T_MAX,
            'ats_method': ATS_METHOD,
            'alpha': ALPHA,
        },
        'dataset': {
            'num_classes': len(class_names),
            'train_samples': len(train_dataloader.dataset),
            'val_samples': len(test_dataloader.dataset),
            'test_samples': len(real_test_dataloader.dataset),
            'class_names': class_names,
        },
        'results': {
            'teacher': {
                'training_time': teacher_time,
                'save_dir': str(TEACHER_DIR),
            },
            'student1_samplewise': results1,
            'student2_classwise': results2,
            'student3_learnable': results3,
            'comparison': comparison_df.to_dict('list'),
        },
    }

    json_path = COMPARISON_DIR / "complete_results.json"
    with open(json_path, 'w') as f:
        json.dump(complete_results, f, indent=4)
    print(f"Complete results saved to {json_path}")

    report_path = COMPARISON_DIR / "experiment_report.txt"
    with open(report_path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("RESNET50 -> EFFICIENTNET-B0 MULTI-ATS KD EXPERIMENT\n")
        f.write("=" * 80 + "\n\n")
        f.write("PHASE 1: TEACHER TRAINING\n")
        f.write("-" * 80 + "\n")
        f.write(f"Training Time: {utils.format_time(teacher_time)}\n")
        f.write(f"Save Directory: {TEACHER_DIR}\n\n")
        f.write("PHASE 2: STUDENT1 - SAMPLEWISE ATS\n")
        f.write("-" * 80 + "\n")
        f.write(f"Test Top-1 Accuracy: {results1['test_top1_accuracy']:.2f}%\n")
        f.write(f"Test Top-3 Accuracy: {results1['test_top3_accuracy']:.2f}%\n")
        f.write(f"Test Loss: {results1['test_loss']:.4f}\n")
        f.write(f"Training Time: {utils.format_time(student1_time)}\n")
        f.write(f"Best Epoch: {results1['best_epoch']}\n")
        f.write(f"Best Val Loss: {results1['best_val_loss']:.4f}\n")
        f.write(f"Save Directory: {STUDENT1_DIR}\n\n")
        f.write("PHASE 3: STUDENT2 - CLASSWISE ATS\n")
        f.write("-" * 80 + "\n")
        f.write(f"Test Top-1 Accuracy: {results2['test_top1_accuracy']:.2f}%\n")
        f.write(f"Test Top-3 Accuracy: {results2['test_top3_accuracy']:.2f}%\n")
        f.write(f"Test Loss: {results2['test_loss']:.4f}\n")
        f.write(f"Training Time: {utils.format_time(student2_time)}\n")
        f.write(f"Best Epoch: {results2['best_epoch']}\n")
        f.write(f"Best Val Loss: {results2['best_val_loss']:.4f}\n")
        f.write(f"Save Directory: {STUDENT2_DIR}\n\n")
        f.write("PHASE 4: STUDENT3 - LEARNABLE ATS\n")
        f.write("-" * 80 + "\n")
        f.write(f"Test Top-1 Accuracy: {results3['test_top1_accuracy']:.2f}%\n")
        f.write(f"Test Top-3 Accuracy: {results3['test_top3_accuracy']:.2f}%\n")
        f.write(f"Test Loss: {results3['test_loss']:.4f}\n")
        f.write(f"Training Time: {utils.format_time(student3_time)}\n")
        f.write(f"Best Epoch: {results3['best_epoch']}\n")
        f.write(f"Best Val Loss: {results3['best_val_loss']:.4f}\n")
        f.write(f"Save Directory: {STUDENT3_DIR}\n\n")
        f.write("COMPARISON SUMMARY\n")
        f.write("-" * 80 + "\n")
        f.write(f"Best Performer: {best_student_name} ATS with {best_accuracy:.2f}% accuracy\n")
        f.write(f"Fastest Training: {fastest_name} ATS\n\n")
        f.write("Comparison Table:\n")
        f.write(comparison_df.to_string(index=False))

    print(f"Experiment report saved to {report_path}")

    experiment_end = timer()
    print("\n" + "=" * 100)
    print("EXPERIMENT COMPLETE!")
    print("=" * 100 + "\n")
    print(f"Total Experiment Time: {utils.format_time(experiment_end - experiment_start)}")
    print(f"Teacher results: {TEACHER_DIR}")
    print(f"Student1 (Samplewise): {STUDENT1_DIR} -> {results1['test_top1_accuracy']:.2f}%")
    print(f"Student2 (Classwise): {STUDENT2_DIR} -> {results2['test_top1_accuracy']:.2f}%")
    print(f"Student3 (Learnable): {STUDENT3_DIR} -> {results3['test_top1_accuracy']:.2f}%")
    print(f"Comparison report directory: {COMPARISON_DIR}\n")


if __name__ == "__main__":
    main()


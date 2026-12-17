print(">>> EXPERIMENT FILE ENTERED <<<")
import time
time.sleep(5)

"""Main experiment script for Knowledge Distillation with Refined Logits (KDRL)

This script trains:
1. ResNet110 Teacher model on the PV_GrapeDataset_Splitted dataset
2. ResNet32 Student model using Refined Logits KD from the trained teacher

Refined Logits improves KD by applying post-processing transformations to make
logits more informative and stable for knowledge transfer.
"""

import os
import torch
import data_setup as data_setup
import engine
import KD_engine_refined_logits as KD_engine
import model_builder
import utils
from pathlib import Path
from torchvision import transforms
from timeit import default_timer as timer
from torchvision.transforms import TrivialAugmentWide


def main():
    print("SCRIPT STARTED")

    # ============================================================================
    # SETUP DIRECTORIES
    # ============================================================================

    SAVE_DIR = Path("Resnet110_Resnet32_Refined_Logits_KD") / "Results"
    SAVE_DIR.mkdir(parents=True, exist_ok=True)

    TEACHER_DIR = SAVE_DIR / "teacher"
    STUDENT_DIR = SAVE_DIR / "student_refined_logits_kd"

    TEACHER_DIR.mkdir(parents=True, exist_ok=True)
    STUDENT_DIR.mkdir(parents=True, exist_ok=True)


    # ============================================================================
    # HYPERPARAMETERS
    # ============================================================================

    TEACHER_EPOCHS = 5
    STUDENT_EPOCHS = 5
    BATCH_SIZE = 32
    STUDENT_LR = 0.0001
    TEACHER_LR = 0.0001
    N_CHANNELS = 3

    # Knowledge Distillation Parameters
    T = 2
    ALPHA = 0.75

    # Refined Logits KD Parameter
    REFINE_METHOD = "center_scale"


    # ============================================================================
    # DATASET PATHS
    # ============================================================================

    train_dir = r"C:\Users\dines\Downloads\VGG16\VGG16\PV_GrapeDataset_Splitted\train"
    test_dir = r"C:\Users\dines\Downloads\VGG16\VGG16\PV_GrapeDataset_Splitted\val"
    real_test_dir = r"C:\Users\dines\Downloads\VGG16\VGG16\PV_GrapeDataset_Splitted\test"


    # ============================================================================
    # DEVICE SETUP
    # ============================================================================

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")


    # ============================================================================
    # DATA TRANSFORMS
    # ============================================================================

    print("LOADING DATASET")

    data_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        TrivialAugmentWide(num_magnitude_bins=31),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    print("Dataset transforms created")

    train_dataloader, test_dataloader, real_test_dataloader, class_names = data_setup.create_dataloaders(
        train_dir=train_dir,
        test_dir=test_dir,
        real_test_dir=real_test_dir,
        transform=data_transform,
        batch_size=BATCH_SIZE,
    )

    print("DATASET LOADED")

    print(f"Number of classes: {len(class_names)}")
    print(f"Classes: {class_names}")
    print(f"Training batches: {len(train_dataloader)}")
    print(f"Validation batches: {len(test_dataloader)}")
    print(f"Test batches: {len(real_test_dataloader)}")


    # Start timer for complete experiment
    start = timer()


    # ============================================================================
    # TEACHER MODEL TRAINING (ResNet110)
    # ============================================================================

    print("BUILDING MODEL")
    print("\n" + "*" * 80)
    print("TRAINING TEACHER MODEL (ResNet110)")
    print("*" * 80 + "\n")

    Teacher = model_builder.MyResNet110(num_classes=len(class_names)).to(device)

    print("Teacher Model Architecture:")
    print("  Model: ResNet110")
    print(f"  Input channels: {N_CHANNELS}")
    print(f"  Output classes: {len(class_names)}")
    print("  Dropout: None\n")

    loss_fn_teacher = torch.nn.CrossEntropyLoss()
    optimizer_teacher = torch.optim.Adam(Teacher.parameters(), lr=TEACHER_LR)

    start_time = timer()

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

    end_time = timer()
    teacher_training_time = end_time - start_time

    print("\n" + "=" * 80)
    print("Teacher Training Complete!")
    print(f"Total Teacher Training Time: {utils.format_time(teacher_training_time)}")
    print("=" * 80 + "\n")

    utils.save_model_summary(
        model=Teacher,
        input_size=[BATCH_SIZE, N_CHANNELS, 224, 224],
        file_path=TEACHER_DIR / "model_summary_teacher.txt",
        use_torchinfo=True,
        device=device,
    )

    print(f"Teacher model summary saved to {TEACHER_DIR}/model_summary_teacher.txt")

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

    print("Teacher model saved!")


    # ============================================================================
    # STUDENT MODEL TRAINING WITH REFINED LOGITS KD (ResNet32)
    # ============================================================================

    print("\n" + "*" * 80)
    print("TRAINING STUDENT MODEL (ResNet32) WITH REFINED LOGITS KD")
    print("*" * 80 + "\n")

    student = model_builder.MyResNet32(num_classes=len(class_names)).to(device)

    print("Student Model Architecture:")
    print("  Model: ResNet32")
    print(f"  Output classes: {len(class_names)}")
    print("Knowledge Distillation Parameters:")
    print(f"  Temperature (T): {T}")
    print(f"  Soft target loss weight: {1-ALPHA}")
    print(f"  Hard target loss weight: {ALPHA}")
    print(f"  Refined Logits Method: {REFINE_METHOD}\n")

    loss_fn_student = torch.nn.CrossEntropyLoss()
    optimizer_student = torch.optim.Adam(student.parameters(), lr=STUDENT_LR)

    start_time = timer()

    KD_engine.train_and_test_with_refined_logits_kd(
        teacher=Teacher,
        student=student,
        train_dataloader=train_dataloader,
        test_dataloader=test_dataloader,
        real_test_dataloader=real_test_dataloader,
        optimizer=optimizer_student,
        loss_fn=loss_fn_student,
        epochs=STUDENT_EPOCHS,
        T=T,
        soft_target_loss_weight=1 - ALPHA,
        ce_loss_weight=ALPHA,
        device=device,
        class_names=class_names,
        save_dir=str(STUDENT_DIR),
        refine_method=REFINE_METHOD,
    )

    end_time = timer()
    student_training_time = end_time - start_time

    print("\n" + "=" * 80)
    print("Student Training Complete!")
    print(f"Total Student Training Time: {utils.format_time(student_training_time)}")
    print("=" * 80 + "\n")

    utils.save_model_summary(
        model=student,
        input_size=[BATCH_SIZE, N_CHANNELS, 224, 224],
        file_path=STUDENT_DIR / "model_summary_student.txt",
        use_torchinfo=True,
        device=device,
    )

    print(f"Student model summary saved to {STUDENT_DIR}/model_summary_student.txt")

    utils.save_model_statistics(
        model=student,
        save_dir=STUDENT_DIR,
        name="Model_Statistics.txt",
        input_size=(N_CHANNELS, 224, 224),
        device=device,
    )

    utils.save_model(
        model=student,
        target_dir=STUDENT_DIR,
        model_name="student_refined_logits_kd_model.pth",
    )


    # ============================================================================
    # EXPERIMENT SUMMARY
    # ============================================================================

    end = timer()
    total_experimentation_time = end - start

    print("\n" + "=" * 80)
    print("EXPERIMENT SUMMARY - ResNet110 -> ResNet32 with Refined Logits KD")
    print("=" * 80)
    print(f"\nTeacher Training Time: {utils.format_time(teacher_training_time)}")
    print(f"Student Training Time: {utils.format_time(student_training_time)}")
    print(f"Total Experiment Time: {utils.format_time(total_experimentation_time)}")
    print(f"\nResults saved in: {SAVE_DIR}")
    print(f"  - Teacher results: {TEACHER_DIR}")
    print(f"  - Student (Refined Logits KD) results: {STUDENT_DIR}")
    print("\nKey Features:")
    print(f"  Refined Logits: {REFINE_METHOD}")
    print(f"  Temperature-based knowledge distillation (T={T})")
    print("  Combined soft and hard target losses")
    print("  Comprehensive metrics and visualizations")
    print("\n" + "=" * 80 + "\n")


if __name__ == "__main__":
    main()

"""Efficient Logit KD experiment: DenseNet256 (teacher) -> DenseNet110 (student)."""

import os
import torch
import data_setup_LS as data_setup
import engine
import KD_engine_efficient_logit as KD_engine
import model_builder
import utils
from pathlib import Path
from torchvision import transforms
from timeit import default_timer as timer
from torchvision.transforms import TrivialAugmentWide


SAVE_DIR = Path("Densenet256_Densenet110_Efficient_Logits_KD") / "Results"
SAVE_DIR.mkdir(parents=True, exist_ok=True)

TEACHER_DIR = SAVE_DIR / "teacher"
STUDENT_DIR = SAVE_DIR / "student_efficient_logit_kd"
TEACHER_DIR.mkdir(parents=True, exist_ok=True)
STUDENT_DIR.mkdir(parents=True, exist_ok=True)

TEACHER_EPOCHS = 5
STUDENT_EPOCHS = 5
BATCH_SIZE = 32
STUDENT_LR = 1e-4
TEACHER_LR = 1e-4
N_CHANNELS = 3

INITIAL_TEMPERATURE = 8.0
FINAL_TEMPERATURE = 2.0
ALPHA = 0.75
FILTER_THRESHOLD = 0.1
WARMUP_EPOCHS = 10

train_dir = r"C:\Users\dines\Downloads\VGG16\VGG16\PV_GrapeDataset_Splitted\train"
test_dir = r"C:\Users\dines\Downloads\VGG16\VGG16\PV_GrapeDataset_Splitted\val"
real_test_dir = r"C:\Users\dines\Downloads\VGG16\VGG16\PV_GrapeDataset_Splitted\test"


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    data_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        TrivialAugmentWide(num_magnitude_bins=31),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    print("\n" + "=" * 80)
    print("LOADING DATASET")
    print("=" * 80)

    train_dataloader, test_dataloader, real_test_dataloader, class_names = data_setup.create_dataloaders(
        train_dir=train_dir,
        test_dir=test_dir,
        real_test_dir=real_test_dir,
        transform=data_transform,
        batch_size=BATCH_SIZE,
    )

    print(f"Number of classes: {len(class_names)}")
    print(f"Classes: {class_names}")
    print(f"Training batches: {len(train_dataloader)}")
    print(f"Validation batches: {len(test_dataloader)}")
    print(f"Test batches: {len(real_test_dataloader)}")

    start = timer()

    print("\n" + "*" * 80)
    print("TRAINING TEACHER MODEL (DenseNet256)")
    print("*" * 80 + "\n")

    Teacher = model_builder.build_densenet256_teacher(num_classes=len(class_names)).to(device)

    print("Teacher Model Architecture:")
    print("  Model: DenseNet256")
    print(f"  Input channels: {N_CHANNELS}")
    print(f"  Output classes: {len(class_names)}")
    print("  Dropout: N/A (LS-KD architecture)\n")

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
        Teacher,
        input_size=[BATCH_SIZE, N_CHANNELS, 224, 224],
        file_path=TEACHER_DIR / "model_summary_teacher.txt",
        use_torchinfo=True,
        device=device,
    )

    print("Teacher model summary saved!")

    utils.save_model_statistics(
        model=Teacher,
        save_dir=TEACHER_DIR,
        name="Model_Statistics.txt",
        input_size=(N_CHANNELS, 224, 224),
        device=device,
    )

    print("Teacher model statistics saved!")

    utils.save_model(
        model=Teacher,
        target_dir=TEACHER_DIR,
        model_name="Teacher_model.pth",
    )

    print("Teacher model saved!")

    print("\n" + "*" * 80)
    print("TRAINING STUDENT MODEL (DenseNet110) WITH ICML 2025 EFFICIENT LOGIT KD")
    print("*" * 80 + "\n")

    student = model_builder.build_densenet110_student(num_classes=len(class_names)).to(device)

    print("Student Model Architecture:")
    print("  Model: DenseNet110")
    print(f"  Output classes: {len(class_names)}")
    print("\nICML 2025 Efficient Logit KD Configuration:")
    print(f"  • Initial Temperature: {INITIAL_TEMPERATURE}")
    print(f"  • Final Temperature: {FINAL_TEMPERATURE}")
    print(f"  • Warmup Epochs: {WARMUP_EPOCHS}")
    print(f"  • Filter Threshold: {FILTER_THRESHOLD}")
    print(f"  • Alpha (KD weight): {1-ALPHA}, CE weight: {ALPHA}\n")

    loss_fn_student = torch.nn.CrossEntropyLoss()
    optimizer_student = torch.optim.Adam(student.parameters(), lr=STUDENT_LR)

    start_time = timer()

    KD_engine.train_and_test_with_efficient_logit_kd(
        teacher=Teacher,
        student=student,
        train_dataloader=train_dataloader,
        test_dataloader=test_dataloader,
        real_test_dataloader=real_test_dataloader,
        optimizer=optimizer_student,
        loss_fn=loss_fn_student,
        epochs=STUDENT_EPOCHS,
        initial_temperature=INITIAL_TEMPERATURE,
        final_temperature=FINAL_TEMPERATURE,
        alpha=ALPHA,
        device=device,
        class_names=class_names,
        save_dir=STUDENT_DIR,
        filter_threshold=FILTER_THRESHOLD,
        warmup_epochs=WARMUP_EPOCHS,
    )

    end_time = timer()
    student_training_time = end_time - start_time

    print("\n" + "=" * 80)
    print("Student Training Complete!")
    print(f"Total Student Training Time: {utils.format_time(student_training_time)}")
    print("=" * 80 + "\n")

    utils.save_model_summary(
        student,
        input_size=[BATCH_SIZE, N_CHANNELS, 224, 224],
        file_path=STUDENT_DIR / "model_summary_student.txt",
        use_torchinfo=True,
        device=device,
    )

    print("Student model summary saved!")

    utils.save_model_statistics(
        model=student,
        save_dir=STUDENT_DIR,
        name="Model_Statistics.txt",
        input_size=(N_CHANNELS, 224, 224),
        device=device,
    )

    print("Student model statistics saved!")

    end = timer()

    total_experimentation_time = end - start

    print("\n" + "=" * 80)
    print("EXPERIMENT SUMMARY - DenseNet256 -> DenseNet110 with Efficient Logit KD")
    print("=" * 80)
    print(f"\nTeacher Training Time: {utils.format_time(teacher_training_time)}")
    print(f"Student Training Time: {utils.format_time(student_training_time)}")
    print(f"Total Experiment Time: {utils.format_time(total_experimentation_time)}")
    print(f"\nResults saved in: {SAVE_DIR}")
    print(f"  - Teacher results: {TEACHER_DIR}")
    print(f"  - Student (Efficient Logit KD) results: {STUDENT_DIR}")
    print("\n" + "=" * 80 + "\n")


if __name__ == "__main__":
    main()

"""LS-KD experiment: DenseNet256 (teacher) -> DenseNet110 (student)."""

import torch
from pathlib import Path
from timeit import default_timer as timer

from torchvision import transforms
from torchvision.transforms import TrivialAugmentWide

import data_setup
import engine
import KD_engine_LS as KD_engine
import model_builder
import utils


SAVE_DIR = Path("Densenet256_Densenet110_LS_KD") / "Results"
SAVE_DIR.mkdir(parents=True, exist_ok=True)

TEACHER_DIR = SAVE_DIR / "teacher"
STUDENT_DIR = SAVE_DIR / "student_ls_kd"

TEACHER_DIR.mkdir(parents=True, exist_ok=True)
STUDENT_DIR.mkdir(parents=True, exist_ok=True)


TEACHER_EPOCHS = 5
STUDENT_EPOCHS = 5
BATCH_SIZE = 32
STUDENT_LR = 1e-4
TEACHER_LR = 1e-4

T = 6.0
ALPHA = 0.75
USE_LOGIT_STANDARDIZATION = True


train_dir = r"C:\Users\dines\Downloads\VGG16\VGG16\PV_GrapeDataset_Splitted\train"
test_dir = r"C:\Users\dines\Downloads\VGG16\VGG16\PV_GrapeDataset_Splitted\val"
real_test_dir = r"C:\Users\dines\Downloads\VGG16\VGG16\PV_GrapeDataset_Splitted\test"


device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")


data_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    TrivialAugmentWide(num_magnitude_bins=31),
    transforms.ToTensor(),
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
print(f"Training batches: {len(train_dataloader)}")
print(f"Validation batches: {len(test_dataloader)}")
print(f"Test batches: {len(real_test_dataloader)}")


start = timer()

print("\n" + "*" * 80)
print("TRAINING TEACHER MODEL (DenseNet256)")
print("*" * 80 + "\n")

Teacher = model_builder.build_densenet256_teacher(num_classes=len(class_names)).to(device)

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
    save_dir=TEACHER_DIR,
    name="model_summary_teacher.txt",
)
utils.save_model_statistics(
    model=Teacher,
    save_dir=TEACHER_DIR,
    name="Model_Statistics.txt",
    input_size=(3, 224, 224),
    device=device,
)
utils.save_model(
    model=Teacher,
    target_dir=TEACHER_DIR,
    model_name="Teacher_model.pth",
)

print(f"Teacher model summary saved to {TEACHER_DIR}/model_summary_teacher.txt")
print("Teacher model saved!\n")


print("\n" + "*" * 80)
print("TRAINING STUDENT MODEL (DenseNet110) WITH LOGIT STANDARDIZATION KD")
print("*" * 80 + "\n")

student = model_builder.build_densenet110_student(num_classes=len(class_names)).to(device)

loss_fn_student = torch.nn.CrossEntropyLoss()
optimizer_student = torch.optim.Adam(student.parameters(), lr=STUDENT_LR)

print("Student Model Architecture:")
print("  Model: DenseNet110")
print(f"  Output classes: {len(class_names)}")
print("Knowledge Distillation Parameters:")
print(f"  Temperature (T): {T}")
print(f"  Soft target loss weight: {1-ALPHA}")
print(f"  Hard target loss weight: {ALPHA}")
print(
    "  Logit Standardization: "
    + ("ENABLED" if USE_LOGIT_STANDARDIZATION else "DISABLED")
    + "\n"
)

start_time = timer()

KD_engine.train_and_test_with_LS_KD(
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
    use_logit_standardization=USE_LOGIT_STANDARDIZATION,
)

end_time = timer()
student_training_time = end_time - start_time

print("\n" + "=" * 80)
print("Student Training Complete!")
print(f"Total Student Training Time: {utils.format_time(student_training_time)}")
print("=" * 80 + "\n")

utils.save_model_summary(
    model=student,
    save_dir=STUDENT_DIR,
    name="model_summary_student.txt",
)
utils.save_model_statistics(
    model=student,
    save_dir=STUDENT_DIR,
    name="Model_Statistics.txt",
    input_size=(3, 224, 224),
    device=device,
)
utils.save_model(
    model=student,
    target_dir=STUDENT_DIR,
    model_name="student_ls_kd_model.pth",
)

print(f"Student model summary saved to {STUDENT_DIR}/model_summary_student.txt")


end = timer()

total_experimentation_time = end - start

print("\n" + "=" * 80)
print("EXPERIMENT SUMMARY - DenseNet256 -> DenseNet110 with LS-KD")
print("=" * 80)
print(f"\nTeacher Training Time: {utils.format_time(teacher_training_time)}")
print(f"Student Training Time: {utils.format_time(student_training_time)}")
print(f"Total Experiment Time: {utils.format_time(total_experimentation_time)}")
print(f"\nResults saved in: {SAVE_DIR}")
print(f"  - Teacher results: {TEACHER_DIR}")
print(f"  - Student (LS-KD) results: {STUDENT_DIR}")
print("\nKey Features:")
print("  ✓ Logit Standardization enabled for stable training")
print(f"  ✓ Temperature-based knowledge distillation (T={T})")
print("  ✓ Combined soft and hard target losses")
print("  ✓ Comprehensive metrics and visualizations")
print("\n" + "=" * 80 + "\n")

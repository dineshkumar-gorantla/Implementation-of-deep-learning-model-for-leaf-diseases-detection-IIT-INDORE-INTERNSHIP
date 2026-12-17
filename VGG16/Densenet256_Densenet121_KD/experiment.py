"""Knowledge distillation experiment: DenseNet256 teacher -> DenseNet121 students.

Trains a DenseNet256 teacher on the grape dataset and then trains two
DenseNet121 students:
- student1: standard training with cross-entropy only;
- student2: training with cross-entropy plus knowledge distillation
  from the DenseNet256 teacher.
"""

import torch
from pathlib import Path
from timeit import default_timer as timer

from torchvision import transforms
from torchvision.transforms import TrivialAugmentWide

import data_setup, engine, KD_engine, model_builder, utils


# Setup saving directory
SAVE_DIR = Path("Densenet256_Densenet121_KD") / "Results"
SAVE_DIR.mkdir(parents=True, exist_ok=True)

TEACHER_DIR = SAVE_DIR / "teacher"
STUDENT1_DIR = SAVE_DIR / "student1"
STUDENT2_DIR = SAVE_DIR / "student2"

TEACHER_DIR.mkdir(parents=True, exist_ok=True)
STUDENT1_DIR.mkdir(parents=True, exist_ok=True)
STUDENT2_DIR.mkdir(parents=True, exist_ok=True)

# Hyperparameters
TEACHER_EPOCHS = 5
STUDENT_EPOCHS = 5
BATCH_SIZE = 32
STUDENT_LR = 0.0001
TEACHER_LR = 0.0001
T = 6
ALPHA = 0.75

# Dataset directories (same grape dataset)
train_dir = r"C:\Users\dines\Downloads\VGG16\VGG16\PV_GrapeDataset_Splitted\train"
test_dir = r"C:\Users\dines\Downloads\VGG16\VGG16\PV_GrapeDataset_Splitted\val"
real_test_dir = r"C:\Users\dines\Downloads\VGG16\VGG16\PV_GrapeDataset_Splitted\test"

# Device
device = "cuda" if torch.cuda.is_available() else "cpu"

# Transforms
data_transform = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        TrivialAugmentWide(num_magnitude_bins=31),
        transforms.ToTensor(),
    ]
)

# Dataloaders
train_dataloader, test_dataloader, real_test_dataloader, class_names = (
    data_setup.create_dataloaders(
        train_dir=train_dir,
        test_dir=test_dir,
        real_test_dir=real_test_dir,
        transform=data_transform,
        batch_size=BATCH_SIZE,
    )
)

# Total experiment timer
start = timer()

# ---------------------------------------------------------------------------
# TEACHER: DenseNet256

print("\n************** Teacher (DenseNet256) training begins **************")

Teacher = model_builder.build_densenet256_teacher(num_classes=len(class_names)).to(device)

loss_fn1 = torch.nn.CrossEntropyLoss()
optimizer1 = torch.optim.Adam(Teacher.parameters(), lr=TEACHER_LR)

start_time = timer()

engine.train_and_test(
    model=Teacher,
    train_dataloader=train_dataloader,
    test_dataloader=test_dataloader,
    real_test_dataloader=real_test_dataloader,
    loss_fn=loss_fn1,
    optimizer=optimizer1,
    epochs=TEACHER_EPOCHS,
    device=device,
    class_names=class_names,
    save_dir=str(TEACHER_DIR),
)

end_time = timer()
experimentation_time = end_time - start_time
print(
    f"\nTotal Experimentation time for Teacher : {utils.format_time(experimentation_time)}"
)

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

print(f"\nModel_summary saved to {TEACHER_DIR}/model_summary_teacher.txt")
print(f"Model_statistics saved to {TEACHER_DIR}/model_statistics.json")

utils.save_model(
    model=Teacher,
    target_dir=TEACHER_DIR,
    model_name="Teacher_model.pth",
)

print("\n-------------------- Teacher DenseNet256 training complete --------------------")

# ---------------------------------------------------------------------------
# STUDENT 1: DenseNet121 (no KD)

print("\n************** Student1 (DenseNet121, no KD) training begins **************")

student1 = model_builder.build_densenet121_student(num_classes=len(class_names))

loss_fn2 = torch.nn.CrossEntropyLoss()
optimizer2 = torch.optim.Adam(student1.parameters(), lr=STUDENT_LR)

start_time = timer()

engine.train_and_test(
    model=student1,
    train_dataloader=train_dataloader,
    test_dataloader=test_dataloader,
    real_test_dataloader=real_test_dataloader,
    loss_fn=loss_fn2,
    optimizer=optimizer2,
    epochs=STUDENT_EPOCHS,
    device=device,
    class_names=class_names,
    save_dir=str(STUDENT1_DIR),
)

end_time = timer()
experimentation_time = end_time - start_time
print(
    f"\nTotal Experimentation time for Student1 : {utils.format_time(experimentation_time)}"
)

utils.save_model_summary(
    model=student1,
    save_dir=STUDENT1_DIR,
    name="model_summary_student1.txt",
)
utils.save_model_statistics(
    model=student1,
    save_dir=STUDENT1_DIR,
    name="Model_Statistics.txt",
    input_size=(3, 224, 224),
    device=device,
)

print(f"\nModel_summary saved to {STUDENT1_DIR}/model_summary_student1.txt")
print(f"Model_statistics saved to {STUDENT1_DIR}/model_statistics.json")

utils.save_model(
    model=student1,
    target_dir=STUDENT1_DIR,
    model_name="student1_model.pth",
)

print("\n-------------------- Student1 DenseNet121 (no KD) training complete --------------------")

# ---------------------------------------------------------------------------
# STUDENT 2: DenseNet121 with CE + KD from DenseNet256

print("\n************** Student2 (DenseNet121, with CE+KD) training begins **************")

student2 = model_builder.build_densenet121_student(num_classes=len(class_names))

loss_fn3 = torch.nn.CrossEntropyLoss()
optimizer3 = torch.optim.Adam(student2.parameters(), lr=STUDENT_LR)

start_time = timer()

KD_engine.train_and_test_with_KD(
    teacher=Teacher,
    student=student2,
    train_dataloader=train_dataloader,
    val_dataloader=test_dataloader,
    test_dataloader=real_test_dataloader,
    optimizer=optimizer3,
    loss_fn=loss_fn3,
    epochs=STUDENT_EPOCHS,
    T=T,
    soft_target_loss_weight=1 - ALPHA,
    ce_loss_weight=ALPHA,
    device=device,
    class_names=class_names,
    save_dir=str(STUDENT2_DIR),
)

end_time = timer()
experimentation_time = end_time - start_time
print(
    f"\nTotal Experimentation time for Student2 : {utils.format_time(experimentation_time)}"
)

utils.save_model_summary(
    model=student2,
    save_dir=STUDENT2_DIR,
    name="model_summary_student2.txt",
)
utils.save_model_statistics(
    model=student2,
    save_dir=STUDENT2_DIR,
    name="Model_Statistics.txt",
    input_size=(3, 224, 224),
    device=device,
)

print(f"\nModel_summary saved to {STUDENT2_DIR}/model_summary_student2.txt")
print(f"Model_statistics saved to {STUDENT2_DIR}/model_statistics.json")

utils.save_model(
    model=student2,
    target_dir=STUDENT2_DIR,
    model_name="student2_model.pth",
)

print("\n-------------------- Student2 DenseNet121 (KD) training complete --------------------")

end = timer()

experimentation_time = end - start
print(
    f"\nComplete time required for the experimentation is : {utils.format_time(experimentation_time)}"
)

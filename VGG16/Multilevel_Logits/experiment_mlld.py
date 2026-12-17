"""
Main experiment script for Multi-Level Logit Distillation (MLLD)

This script trains:
1. VGG16_MLLD Teacher model on your custom dataset
2. MobileNetV3Large_MLLD Student model using Multi-Level Logit Distillation

MLLD extracts intermediate layer outputs from both teacher and student,
computing knowledge distillation losses at multiple levels for improved transfer.

Update dataset paths and hyperparameters as needed.
"""

import os
import torch
import data_setup_LS as data_setup
import engine
import KD_engine_mlld as KD_engine
import model_builder_mlld
import utils
from pathlib import Path
from torchvision import transforms
from timeit import default_timer as timer
from torchvision.transforms import TrivialAugmentWide

# ============================================================================
# SETUP DIRECTORIES
# ============================================================================

SAVE_DIR = Path("Save_dir_MLLD")
SAVE_DIR.mkdir(parents=True, exist_ok=True)

TEACHER_DIR = SAVE_DIR / "teacher"
STUDENT_DIR = SAVE_DIR / "student_mlld"

TEACHER_DIR.mkdir(parents=True, exist_ok=True)
STUDENT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================================
# HYPERPARAMETERS
# ============================================================================

TEACHER_EPOCHS = 100
STUDENT_EPOCHS = 10
BATCH_SIZE = 32
STUDENT_LR = 0.0001
TEACHER_LR = 0.0001
N_CHANNELS = 3

# Knowledge Distillation Parameters
T = 2                    # Temperature
ALPHA = 0.75             # CE vs KD weight balance

# MLLD Parameters
# Weights for each level: [level1, level2, level3, final]
# Controls contribution of each layer to total KD loss
LEVEL_WEIGHTS = [0.25, 0.25, 0.25, 0.25]  # Equal contribution

# ============================================================================
# DATASET PATHS - UPDATE THESE FOR YOUR CUSTOM DATASET
# ============================================================================

train_dir = "/home/karan/Karan_Updated_Model_Code/Dataset/SoyMCSplitBigData/train"      # Update this path
test_dir = "/home/karan/Karan_Updated_Model_Code/Dataset/SoyMCSplitBigData/val"         # Update this path
real_test_dir = "/home/karan/Karan_Updated_Model_Code/Dataset/SoyMCSplitBigData/test"   # Update this path

# ============================================================================
# DEVICE SETUP
# ============================================================================

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# ============================================================================
# DATA TRANSFORMS
# ============================================================================

data_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    TrivialAugmentWide(num_magnitude_bins=31),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

print("\n" + "="*80)
print("LOADING DATASET")
print("="*80)

# Create DataLoaders
train_dataloader, test_dataloader, real_test_dataloader, class_names = data_setup.create_dataloaders(
    train_dir=train_dir,
    test_dir=test_dir,
    real_test_dir=real_test_dir,
    transform=data_transform,
    batch_size=BATCH_SIZE
)

print(f"Number of classes: {len(class_names)}")
print(f"Classes: {class_names}")
print(f"Training batches: {len(train_dataloader)}")
print(f"Validation batches: {len(test_dataloader)}")
print(f"Test batches: {len(real_test_dataloader)}")

start = timer()

# ============================================================================
# TEACHER MODEL TRAINING
# ============================================================================

print(f"\n{'*'*80}")
print("TRAINING TEACHER MODEL (VGG16_MLLD)")
print(f"{'*'*80}\n")

# Create VGG16_MLLD teacher model
Teacher = model_builder_mlld.VGG16_MLLD(
    input_shape=N_CHANNELS,
    output_shape=len(class_names),
    dropout=0.1
).to(device)

print(f"Teacher Model Architecture:")
print(f"  Model: VGG16 with Multi-Level Outputs")
print(f"  Input channels: {N_CHANNELS}")
print(f"  Output classes: {len(class_names)}")
print(f"  Dropout: 0.1")
print(f"  Intermediate levels: 3 (early, middle, late)")
print(f"  + Final output layer\n")

# Set loss and optimizer
loss_fn_teacher = torch.nn.CrossEntropyLoss()
optimizer_teacher = torch.optim.Adam(Teacher.parameters(), lr=TEACHER_LR)

# Train teacher (standard supervised learning, no distillation)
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
    save_dir=TEACHER_DIR
)

end_time = timer()
teacher_training_time = end_time - start_time

print(f"\n{'='*80}")
print(f"Teacher Training Complete!")
print(f"Total Teacher Training Time: {utils.format_time(teacher_training_time)}")
print(f"{'='*80}\n")

# Save teacher model summary
utils.save_model_summary(
    Teacher,
    input_size=[BATCH_SIZE, N_CHANNELS, 224, 224],
    file_path=TEACHER_DIR / "model_summary_teacher.txt",
    use_torchinfo=True,
    device=device
)

print(f"Teacher model summary saved!")

# Save teacher model
utils.save_model(
    model=Teacher,
    target_dir=TEACHER_DIR,
    model_name="Teacher_model.pth"
)

print(f"Teacher model saved!")

# ============================================================================
# STUDENT MODEL TRAINING WITH MLLD
# ============================================================================

print(f"\n{'*'*80}")
print("TRAINING STUDENT MODEL (MobileNetV3Large_MLLD) WITH MULTI-LEVEL KD")
print(f"{'*'*80}\n")

# Create MobileNetV3Large_MLLD student model
student = model_builder_mlld.MobileNetV3Large_MLLD(
    num_classes=len(class_names)
).to(device)

print(f"Student Model Architecture:")
print(f"  Model: MobileNetV3 Large with Multi-Level Outputs")
print(f"  Output classes: {len(class_names)}")
print(f"  Intermediate levels: 3 (early, middle, late)")
print(f"  + Final output layer\n")

print(f"Multi-Level Logit Distillation Configuration:")
print(f"  Temperature (T): {T}")
print(f"  KD loss weight (soft targets): {1-ALPHA}")
print(f"  CE loss weight (hard targets): {ALPHA}")
print(f"  Level 1 weight (early layers): {LEVEL_WEIGHTS[0]}")
print(f"  Level 2 weight (middle layers): {LEVEL_WEIGHTS[1]}")
print(f"  Level 3 weight (late layers): {LEVEL_WEIGHTS[2]}")
print(f"  Final level weight (output): {LEVEL_WEIGHTS[3]}\n")

print(f"MLLD Benefits:")
print(f"  ✓ Multi-scale knowledge transfer")
print(f"  ✓ Richer feature alignment")
print(f"  ✓ Better convergence")
print(f"  ✓ Improved student generalization\n")

# Set loss and optimizer
loss_fn_student = torch.nn.CrossEntropyLoss()
optimizer_student = torch.optim.Adam(student.parameters(), lr=STUDENT_LR)

# Train student with MLLD
start_time = timer()

KD_engine.train_and_test_with_mlld(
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
    save_dir=STUDENT_DIR,
    level_weights=LEVEL_WEIGHTS
)

end_time = timer()
student_training_time = end_time - start_time

print(f"\n{'='*80}")
print(f"Student Training Complete!")
print(f"Total Student Training Time: {utils.format_time(student_training_time)}")
print(f"{'='*80}\n")

# Save student model summary
utils.save_model_summary(
    student,
    input_size=[BATCH_SIZE, N_CHANNELS, 224, 224],
    file_path=STUDENT_DIR / "model_summary_student.txt",
    use_torchinfo=True,
    device=device
)

print(f"Student model summary saved!")

# ============================================================================
# EXPERIMENT SUMMARY
# ============================================================================

end = timer()
total_experimentation_time = end - start

print(f"\n{'='*80}")
print("EXPERIMENT SUMMARY - MULTI-LEVEL LOGIT DISTILLATION (MLLD)")
print(f"{'='*80}")
print(f"\nTeacher Training Time: {utils.format_time(teacher_training_time)}")
print(f"Student Training Time: {utils.format_time(student_training_time)}")
print(f"Total Experiment Time: {utils.format_time(total_experimentation_time)}")
print(f"\nResults saved in: {SAVE_DIR}")
print(f"  - Teacher results: {TEACHER_DIR}")
print(f"  - Student (MLLD) results: {STUDENT_DIR}")
print(f"\nKey Metrics:")
print(f"  ✓ Multi-Level Distillation: 3 intermediate levels + final")
print(f"  ✓ Temperature-based KD (T={T})")
print(f"  ✓ Weighted level contributions (equal: {LEVEL_WEIGHTS})")
print(f"  ✓ Combined soft and hard target losses")
print(f"  ✓ Comprehensive metrics and visualizations")
print(f"\nMLLD Advantages:")
print(f"  • Better knowledge transfer at multiple depths")
print(f"  • Improved student model performance")
print(f"  • Enhanced convergence properties")
print(f"  • Richer intermediate feature alignment")
print(f"\nTo adjust level weights, change LEVEL_WEIGHTS in this script and re-run!")
print(f"Example: LEVEL_WEIGHTS = [0.1, 0.2, 0.3, 0.4]  # More weight to final")
print(f"\n{'='*80}\n")

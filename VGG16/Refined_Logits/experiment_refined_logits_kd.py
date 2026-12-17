"""
Main experiment script for Knowledge Distillation with Refined Logits (KDRL)

This script trains:
1. VGG16 Teacher model on your custom dataset
2. MobileNetV3 Student model using Refined Logits KD from the trained teacher

Refined Logits improves KD by applying post-processing transformations to make
logits more informative and stable for knowledge transfer.

Update dataset paths and hyperparameters as needed.
"""

import os
import torch
import data_setup_LS as data_setup
import engine
import KD_engine_refined_logits as KD_engine
import model_builder
import utils
from pathlib import Path
from torchvision import transforms
from timeit import default_timer as timer
from torchvision.transforms import TrivialAugmentWide

# ============================================================================
# SETUP DIRECTORIES
# ============================================================================

SAVE_DIR = Path("Save_dir_Refined_Logits_KD")
SAVE_DIR.mkdir(parents=True, exist_ok=True)

# Create subdirectories for saving models and results
TEACHER_DIR = SAVE_DIR / "teacher"
STUDENT_DIR = SAVE_DIR / "student_refined_logits_kd"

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
T = 2                    # Temperature for softmax
ALPHA = 0.75             # Balance between soft targets (1-ALPHA) and hard targets (ALPHA)

# Refined Logits KD Parameter
# Available methods:
# - 'center_scale': Center and scale logits (recommended)
# - 'scale_only': Scale logits only
# - 'center_only': Center logits only
# - 'full_refine': Full refinement with clipping
# - 'temperature_scale': Scale by temperature
REFINE_METHOD = "center_scale"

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

# Starting timer for complete experiment
start = timer()

# ============================================================================
# TEACHER MODEL TRAINING
# ============================================================================

print(f"\n{'*'*80}")
print("TRAINING TEACHER MODEL (VGG16)")
print(f"{'*'*80}\n")

# Create VGG16 teacher model
Teacher = model_builder.VGG16(
    input_shape=N_CHANNELS,
    output_shape=len(class_names),
    dropout=0.1
).to(device)

print(f"Teacher Model Architecture:")
print(f"  Model: VGG16")
print(f"  Input channels: {N_CHANNELS}")
print(f"  Output classes: {len(class_names)}")
print(f"  Dropout: 0.1\n")

# Set loss and optimizer for teacher
loss_fn_teacher = torch.nn.CrossEntropyLoss()
optimizer_teacher = torch.optim.Adam(Teacher.parameters(), lr=TEACHER_LR)

# Train teacher model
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

print(f"Teacher model summary saved to {TEACHER_DIR}/model_summary_teacher.txt")

# Save teacher model
utils.save_model(
    model=Teacher,
    target_dir=TEACHER_DIR,
    model_name="Teacher_model.pth"
)

print(f"Teacher model saved!")

# ============================================================================
# STUDENT MODEL TRAINING WITH REFINED LOGITS KD
# ============================================================================

print(f"\n{'*'*80}")
print("TRAINING STUDENT MODEL (MobileNetV3) WITH REFINED LOGITS KD")
print(f"{'*'*80}\n")

# Create MobileNetV3 student model
student = model_builder.MobileNetV3Large(num_classes=len(class_names)).to(device)

print(f"Student Model Architecture:")
print(f"  Model: MobileNetV3 Large")
print(f"  Output classes: {len(class_names)}")
print(f"Knowledge Distillation Parameters:")
print(f"  Temperature (T): {T}")
print(f"  Soft target loss weight: {1-ALPHA}")
print(f"  Hard target loss weight: {ALPHA}")
print(f"  Refined Logits Method: {REFINE_METHOD}\n")

# Set loss and optimizer for student
loss_fn_student = torch.nn.CrossEntropyLoss()
optimizer_student = torch.optim.Adam(student.parameters(), lr=STUDENT_LR)

# Train student with Refined Logits KD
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
    save_dir=STUDENT_DIR,
    refine_method=REFINE_METHOD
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

print(f"Student model summary saved to {STUDENT_DIR}/model_summary_student.txt")

# ============================================================================
# EXPERIMENT SUMMARY
# ============================================================================

end = timer()
total_experimentation_time = end - start

print(f"\n{'='*80}")
print("EXPERIMENT SUMMARY - REFINED LOGITS KD")
print(f"{'='*80}")
print(f"\nTeacher Training Time: {utils.format_time(teacher_training_time)}")
print(f"Student Training Time: {utils.format_time(student_training_time)}")
print(f"Total Experiment Time: {utils.format_time(total_experimentation_time)}")
print(f"\nResults saved in: {SAVE_DIR}")
print(f"  - Teacher results: {TEACHER_DIR}")
print(f"  - Student (Refined Logits KD) results: {STUDENT_DIR}")
print(f"\nKey Features:")
print(f"  ✓ Refined Logits: {REFINE_METHOD}")
print(f"  ✓ Temperature-based knowledge distillation (T={T})")
print(f"  ✓ Combined soft and hard target losses")
print(f"  ✓ Comprehensive metrics and visualizations")
print(f"\nAvailable Refinement Methods:")
print(f"  • center_scale: Center and scale logits (CURRENT)")
print(f"  • scale_only: Scale logits only")
print(f"  • center_only: Center logits only")
print(f"  • full_refine: Full refinement with clipping")
print(f"  • temperature_scale: Scale by temperature")
print(f"\nTo try different methods, change REFINE_METHOD in this script and re-run!")
print(f"\n{'='*80}\n")

"""
Main experiment script for ICML 2025 Efficient Logit-based Knowledge Distillation

This script trains:
1. VGG16 Teacher model on your custom dataset
2. MobileNetV3 Student model using ICML 2025 Efficient Logit-based KD

ICML 2025 Method Features:
- Efficient logit filtering for selective distillation
- Calibrated temperature scheduling
- Confidence matching for stability
- Reduced computational overhead

Update dataset paths and hyperparameters as needed.
"""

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

# ============================================================================
# SETUP DIRECTORIES
# ============================================================================

SAVE_DIR = Path("Save_dir_Efficient_Logit_KD")
SAVE_DIR.mkdir(parents=True, exist_ok=True)

TEACHER_DIR = SAVE_DIR / "teacher"
STUDENT_DIR = SAVE_DIR / "student_efficient_logit_kd"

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

# ICML 2025 Efficient Logit KD Parameters
INITIAL_TEMPERATURE = 8.0          # Higher initial temp for smooth learning
FINAL_TEMPERATURE = 2.0            # Lower final temp for sharper targets
ALPHA = 0.75                       # Balance: (1-ALPHA)*KD + ALPHA*CE
FILTER_THRESHOLD = 0.1             # Entropy threshold for logit filtering
WARMUP_EPOCHS = 10                 # Epochs for temperature warmup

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

print(f"Teacher model summary saved!")

# Save teacher model
utils.save_model(
    model=Teacher,
    target_dir=TEACHER_DIR,
    model_name="Teacher_model.pth"
)

print(f"Teacher model saved!")

# ============================================================================
# STUDENT MODEL TRAINING WITH ICML 2025 EFFICIENT LOGIT KD
# ============================================================================

print(f"\n{'*'*80}")
print("TRAINING STUDENT MODEL (MobileNetV3) WITH ICML 2025 EFFICIENT LOGIT KD")
print(f"{'*'*80}\n")

# Create MobileNetV3 student model
student = model_builder.MobileNetV3Large(num_classes=len(class_names)).to(device)

print(f"Student Model Architecture:")
print(f"  Model: MobileNetV3 Large")
print(f"  Output classes: {len(class_names)}")
print(f"\nICML 2025 Efficient Logit KD Configuration:")
print(f"  • Initial Temperature: {INITIAL_TEMPERATURE}")
print(f"  • Final Temperature: {FINAL_TEMPERATURE}")
print(f"  • Warmup Epochs: {WARMUP_EPOCHS}")
print(f"  • Filter Threshold: {FILTER_THRESHOLD}")
print(f"  • Alpha (KD weight): {1-ALPHA}, CE weight: {ALPHA}\n")

print(f"ICML 2025 Key Features:")
print(f"  ✓ Efficient logit filtering (selective distillation)")
print(f"  ✓ Calibrated temperature scheduling (warmup + annealing)")
print(f"  ✓ Confidence matching (training stability)")
print(f"  ✓ Reduced computational overhead")
print(f"  ✓ Improved student generalization\n")

# Set loss and optimizer for student
loss_fn_student = torch.nn.CrossEntropyLoss()
optimizer_student = torch.optim.Adam(student.parameters(), lr=STUDENT_LR)

# Train student with ICML 2025 Efficient Logit KD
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
    warmup_epochs=WARMUP_EPOCHS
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
print("EXPERIMENT SUMMARY - ICML 2025 EFFICIENT LOGIT-BASED KD")
print(f"{'='*80}")
print(f"\nTeacher Training Time: {utils.format_time(teacher_training_time)}")
print(f"Student Training Time: {utils.format_time(student_training_time)}")
print(f"Total Experiment Time: {utils.format_time(total_experimentation_time)}")
print(f"\nResults saved in: {SAVE_DIR}")
print(f"  - Teacher results: {TEACHER_DIR}")
print(f"  - Student (ICML 2025 Efficient Logit KD) results: {STUDENT_DIR}")
print(f"\nKey Features:")
print(f"  ✓ ICML 2025 Efficient Logit-based Distillation")
print(f"  ✓ Selective logit filtering (entropy-based)")
print(f"  ✓ Temperature scheduling (warmup + annealing)")
print(f"  ✓ Confidence matching for stability")
print(f"  ✓ Comprehensive metrics and visualizations")
print(f"\nMethodology:")
print(f"  1. Filter logits based on entropy (focus on uncertain predictions)")
print(f"  2. Schedule temperature for stable convergence")
print(f"  3. Match student and teacher confidence")
print(f"  4. Combine KD loss + CE loss")
print(f"\nExpected Benefits:")
print(f"  • Faster training convergence")
print(f"  • Better student model quality")
print(f"  • Reduced computational overhead")
print(f"  • More stable training dynamics")
print(f"\n{'='*80}\n")

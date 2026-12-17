#pip install split-folders
import splitfolders

# Path to your dataset folder
input_folder = r"C:\Users\dines\OneDrive\Desktop\1_Maize_Dataset\data"  

# This will create output/train, output/val, output/test
splitfolders.ratio(
    input_folder,
    output="dataset_split",
    seed=42,  # for reproducibility
    ratio=(0.7, 0.2, 0.1)  # train: 70%, val: 20%, test: 10%
)
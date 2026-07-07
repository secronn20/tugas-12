import os
import shutil
import random
from sklearn.model_selection import train_test_split

SOURCE_DIR = "dataset"
OUTPUT_DIR = "dataset_split"

train_ratio = 0.7
val_ratio = 0.15
test_ratio = 0.15

os.makedirs(OUTPUT_DIR, exist_ok=True)

for class_name in os.listdir(SOURCE_DIR):

    class_path = os.path.join(SOURCE_DIR, class_name)

    if not os.path.isdir(class_path):
        continue

    images = os.listdir(class_path)
    random.shuffle(images)

    train_files, temp_files = train_test_split(
        images,
        test_size=(1 - train_ratio),
        random_state=42
    )

    val_files, test_files = train_test_split(
        temp_files,
        test_size=0.5,
        random_state=42
    )

    for split_name, split_files in {
        "train": train_files,
        "validation": val_files,
        "test": test_files
    }.items():

        split_class_dir = os.path.join(
            OUTPUT_DIR,
            split_name,
            class_name
        )

        os.makedirs(split_class_dir, exist_ok=True)

        for file in split_files:
            src = os.path.join(class_path, file)
            dst = os.path.join(split_class_dir, file)
            shutil.copy2(src, dst)

print("Dataset berhasil dibagi!")
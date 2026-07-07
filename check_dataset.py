import os
from PIL import Image

dataset = "dataset_split"

bad_files = []

for root, dirs, files in os.walk(dataset):
    for file in files:

        path = os.path.join(root, file)

        try:
            img = Image.open(path)
            img.verify()

        except Exception:
            bad_files.append(path)

print("="*50)
print("FILE RUSAK")
print("="*50)

for f in bad_files:
    print(f)

print()
print("Jumlah file rusak :", len(bad_files))
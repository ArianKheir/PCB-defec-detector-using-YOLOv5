import numpy as np
from pathlib import Path
import cv2
import yaml


def check_dataset(data_yaml_path):
    # Load data.yaml
    with open(data_yaml_path, 'r') as f:
        data = yaml.safe_load(f)

    print("🔍 Checking dataset...")
    print(f"Dataset path: {data['path']}")
    print(f"Classes: {data['names']}")
    print(f"Number of classes: {data['nc']}")

    # Check each split
    for split in ['train', 'val', 'test']:
        print(f"\n📁 Checking {split} split...")

        # Check images
        img_dir = Path(data['path']) / split / 'images'
        lbl_dir = Path(data['path']) / split / 'labels'

        if not img_dir.exists():
            print(f"❌ Missing images directory: {img_dir}")
            continue

        if not lbl_dir.exists():
            print(f"❌ Missing labels directory: {lbl_dir}")
            continue

        images = list(img_dir.glob('*.*'))
        labels = list(lbl_dir.glob('*.txt'))

        print(f"Images found: {len(images)}")
        print(f"Labels found: {len(labels)}")

        # Check correspondence
        img_stems = {img.stem for img in images}
        lbl_stems = {lbl.stem for lbl in labels}

        missing_labels = img_stems - lbl_stems
        missing_images = lbl_stems - img_stems

        if missing_labels:
            print(f"❌ Images without labels: {len(missing_labels)}")
            for stem in list(missing_labels)[:3]:
                print(f"   - {stem}.*")

        if missing_images:
            print(f"❌ Labels without images: {len(missing_images)}")
            for stem in list(missing_images)[:3]:
                print(f"   - {stem}.txt")

        # Check label content
        invalid_boxes = 0
        empty_files = 0
        total_objects = 0
        class_counts = {i: 0 for i in range(data['nc'])}

        for lbl_file in labels[:100]:  # Check first 100 files
            try:
                with open(lbl_file, 'r') as f:
                    lines = f.readlines()

                if not lines:
                    empty_files += 1
                    continue

                for line in lines:
                    parts = line.strip().split()
                    if len(parts) != 5:
                        print(f"❌ Invalid line format in {lbl_file.name}: {line}")
                        continue

                    cls_id, cx, cy, w, h = map(float, parts)
                    cls_id = int(cls_id)

                    # Check class ID
                    if cls_id < 0 or cls_id >= data['nc']:
                        print(f"❌ Invalid class ID {cls_id} in {lbl_file.name}")
                        invalid_boxes += 1
                        continue

                    # Check normalized coordinates
                    if any(not (0 <= x <= 1) for x in [cx, cy, w, h]):
                        print(f"❌ Invalid bbox values in {lbl_file.name}: {cx}, {cy}, {w}, {h}")
                        invalid_boxes += 1
                        continue

                    # Check for extremely small boxes
                    if w < 0.001 or h < 0.001:
                        print(f"⚠️  Very small box in {lbl_file.name}: w={w:.6f}, h={h:.6f}")

                    class_counts[cls_id] += 1
                    total_objects += 1

            except Exception as e:
                print(f"❌ Error reading {lbl_file.name}: {e}")

        print(f"Total objects: {total_objects}")
        print(f"Class distribution: {class_counts}")
        print(f"Invalid boxes: {invalid_boxes}")
        print(f"Empty label files: {empty_files}")

        # Check image formats
        corrupt_images = 0
        for img_file in images[:10]:  # Check first 10 images
            try:
                img = cv2.imread(str(img_file))
                if img is None:
                    print(f"❌ Corrupt image: {img_file.name}")
                    corrupt_images += 1
                else:
                    # Check if image has valid dimensions
                    if img.shape[0] == 0 or img.shape[1] == 0:
                        print(f"❌ Zero-dimension image: {img_file.name}")
                        corrupt_images += 1
            except Exception as e:
                print(f"❌ Error reading image {img_file.name}: {e}")
                corrupt_images += 1

        if corrupt_images > 0:
            print(f"Corrupt images found: {corrupt_images}")


if __name__ == "__main__":
    check_dataset('data/baseline/data.yaml')
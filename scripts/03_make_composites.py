#!/usr/bin/env python3
"""
Make template-aware composite images for Model B (no codebase hacks).

For each DeepPCB pair, generate a 3-channel composite:
  C0 = grayscale(Test), C1 = grayscale(Template), C2 = absdiff(C0, C1)

Why: Encodes template information like SEPD-style differencing while
keeping images 3-channel, so stock YOLOv5 training works out-of-the-box.

Inputs
------
- pairs.csv produced by 02_convert_to_yolo.py (columns: split,test_img,template_img,anno_file)
- baseline_root containing train/val/test images+labels for Model A

Outputs
-------
- enhanced_root with identical split structure, images replaced by composites
- Copies labels 1:1 from baseline (same stems)
- Writes an enhanced data.yaml by reusing class names/nc from baseline

Usage
-----
python scripts/03_make_composites.py --pairs_csv data/baseline/pairs.csv --baseline_root data/baseline --enhanced_root data/enhanced --img_size 0

Then train Model B on data/enhanced/data.yaml with the usual YOLOv5 train.py.
"""
from __future__ import annotations
import argparse
import csv
from pathlib import Path
import shutil

import cv2
import numpy as np


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def read_gray(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img


def write_composite(test_img: Path, templ_img: Path, out_path: Path, img_size: int = 0):
    t = read_gray(test_img)
    r = read_gray(templ_img)

    # Resize template to match test if needed
    if r.shape != t.shape:
        r = cv2.resize(r, (t.shape[1], t.shape[0]), interpolation=cv2.INTER_AREA)

    # Optional resize to square size for speed/consistency in training
    if img_size and img_size > 0:
        t = cv2.resize(t, (img_size, img_size), interpolation=cv2.INTER_AREA)
        r = cv2.resize(r, (img_size, img_size), interpolation=cv2.INTER_AREA)

    d = cv2.absdiff(t, r)

    comp = np.dstack([t, r, d]).astype(np.uint8)  # HxWx3
    ensure_dir(out_path.parent)
    # Save as PNG to avoid extra JPEG artifacts
    cv2.imwrite(str(out_path.with_suffix('.png')), comp)


def make_enhanced_yaml(baseline_yaml: Path, enhanced_yaml: Path, enhanced_root: Path):
    # Minimal parse: copy names and nc from baseline, rewrite path
    names_line = None
    nc_line = None
    with open(baseline_yaml, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    for ln in lines:
        s = ln.strip()
        if s.startswith('names:'):
            names_line = s
        if s.startswith('nc:'):
            # keep the whole line (e.g., 'nc: 6')
            nc_line = s
    if names_line is None or nc_line is None:
        raise RuntimeError("Could not find 'names' or 'nc' in baseline data.yaml")

    text = (
        "# Auto-generated for template-aware composites"
        f"path: '{enhanced_root.resolve()}'"
        "train: train/images"
        "val: val/images"
        "test: test/images"
        f"{nc_line}"
        f"{names_line}"
    )
    with open(enhanced_yaml, 'w', encoding='utf-8') as f:
        f.write(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs_csv', type=Path, required=True,
                    help='CSV from 02_convert_to_yolo.py (split,test_img,template_img,anno_file)')
    ap.add_argument('--baseline_root', type=Path, required=True,
                    help='Path to baseline dataset root (with train/val/test subfolders)')
    ap.add_argument('--enhanced_root', type=Path, required=True,
                    help='Output root for enhanced dataset')
    ap.add_argument('--img_size', type=int, default=0,
                    help='0=keep original size; >0 forces square size (e.g., 640)')
    args = ap.parse_args()

    ensure_dir(args.enhanced_root)

    # Prepare subdirs
    for split in ['train', 'val', 'test']:
        ensure_dir(args.enhanced_root / split / 'images')
        ensure_dir(args.enhanced_root / split / 'labels')

    # Build a quick index of label files from baseline
    def lbl_path_baseline(split: str, stem: str) -> Path:
        return args.baseline_root / split / 'labels' / f"{stem}.txt"

    # Process rows
    n_rows = 0
    n_done = 0
    with open(args.pairs_csv, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        required = {'split', 'test_img', 'template_img', 'anno_file'}
        if not required.issubset(reader.fieldnames or {}):
            raise SystemExit("pairs.csv missing expected headers: split,test_img,template_img,anno_file")
        for row in reader:
            n_rows += 1
            split = row['split']
            test_img = Path(row['test_img'])
            templ_img = Path(row['template_img'])

            # Output composite image path mirrors test image stem
            stem = test_img.stem
            out_img = args.enhanced_root / split / 'images' / (stem + '.png')

            try:
                write_composite(test_img, templ_img, out_img, img_size=args.img_size)
            except Exception as e:
                print(f"[WARN] Skipping {test_img.name}: {e}")
                continue

            # Copy label 1:1 from baseline
            src_lbl = lbl_path_baseline(split, stem)
            dst_lbl = args.enhanced_root / split / 'labels' / (stem + '.txt')
            if src_lbl.exists():
                shutil.copy2(src_lbl, dst_lbl)
            else:
                # Create empty label file if missing (rare)
                dst_lbl.write_text('', encoding='utf-8')

            n_done += 1

    # Write data.yaml for enhanced based on baseline
    baseline_yaml = args.baseline_root / 'data.yaml'
    enhanced_yaml = args.enhanced_root / 'data.yaml'
    make_enhanced_yaml(baseline_yaml, enhanced_yaml, args.enhanced_root)

    print(f"[OK] Enhanced dataset written to: {args.enhanced_root}")
    print(f"     Images (composites): {n_done}/{n_rows}")
    print(f"     data.yaml: {enhanced_yaml}")


if __name__ == '__main__':
    main()
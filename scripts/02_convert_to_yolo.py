#!/usr/bin/env python3
"""
Convert DeepPCB annotations (x1,y1,x2,y2,type) into YOLOv5/8 dataset layout.

What it does
------------
1) Discovers records (tested image, template image, annotation) under --source_root
2) Converts each annotation to YOLO format (class cx cy w h normalized)
3) Splits into train/val/test with a fixed seed and copies images/labels
4) Writes a data.yaml and a pairs.csv (for template-aware composites later)

Usage
-----
python scripts/02_convert_to_yolo.py \
  --source_root data/source/deeppcb \
  --out_root data/baseline \
  --train 0.8 --val 0.1 --test 0.1 \
  --names "open,short,mousebite,spur,copper,pin-hole" \
  --seed 1337

The resulting tree
------------------
<out_root>/
  data.yaml
  pairs.csv                    # mapping for composites
  train/images/*.jpg
  train/labels/*.txt
  val/images/*.jpg
  val/labels/*.txt
  test/images/*.jpg
  test/labels/*.txt

Notes
-----
- Class IDs in DeepPCB are 1..6; we map to YOLO indices 0..5 by (id-1)
- Empty annotation files are allowed (rare), producing empty .txt label files
- If images are not 640x640 for any reason, we read actual width/height for normalization
"""
from __future__ import annotations
import argparse
import csv
import json
import math
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
import re
from typing import List, Tuple

import cv2

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

DEEPPCB_ID_TO_NAME = {
    1: "open",
    2: "short",
    3: "mousebite",
    4: "spur",
    5: "copper",
    6: "pin-hole",
}


@dataclass
class Record:
    test_img: Path
    template_img: Path
    anno_file: Path


def find_all_records(source_root: Path) -> list[Record]:
    """Return DeepPCB records by matching *_test.* ↔ *_temp.* ↔ *.txt in the same tree."""
    source_root = source_root.resolve()

    # First, find all annotation files
    anno_files = list(source_root.rglob("*.txt"))
    print(f"Found {len(anno_files)} annotation files")

    records: list[Record] = []

    for anno in anno_files:
        # Extract base ID from annotation filename (e.g., "00041000.txt" → "00041000")
        base_id = anno.stem

        # Look for corresponding test and template images
        test_patterns = [f"{base_id}_test.*", f"{base_id}_test.*"]
        temp_patterns = [f"{base_id}_temp.*", f"{base_id}_temp.*"]

        test_img = None
        template_img = None

        # Try to find test image
        for pattern in test_patterns:
            matches = list(source_root.rglob(pattern))
            if matches:
                test_img = matches[0]
                break

        # Try to find template image
        for pattern in temp_patterns:
            matches = list(source_root.rglob(pattern))
            if matches:
                template_img = matches[0]
                break

        if test_img and template_img and test_img.exists() and template_img.exists():
            records.append(Record(test_img, template_img, anno))
        else:
            missing = []
            if not test_img or not test_img.exists():
                missing.append("test image")
            if not template_img or not template_img.exists():
                missing.append("template image")
            print(f"[WARN] Skip {base_id}: missing {', '.join(missing)}")

    return records


def parse_ann_line(line: str) -> Tuple[float, float, float, float, int] | None:
    """Parse a single annotation line: x1 y1 x2 y2 type OR x1,y1,x2,y2,type"""
    line = line.strip()
    if not line:
        return None

    # Try space separation first (since that's what your files use)
    if ' ' in line:
        parts = re.split(r"\s+", line)
    # Fall back to comma separation
    elif ',' in line:
        parts = re.split(r"\s*,\s*", line)
    else:
        return None

    if len(parts) != 5:
        return None

    try:
        x1, y1, x2, y2 = map(float, parts[:4])
        cls = int(float(parts[4]))  # tolerate '3' or '3.0'
    except ValueError:
        return None

    if cls <= 0 or cls > 6:
        return None

    return x1, y1, x2, y2, cls


def to_yolo_bbox(x1: float, y1: float, x2: float, y2: float, W: int, H: int) -> Tuple[float, float, float, float]:
    # clamp and convert to center format normalized [0,1]
    x1c = max(0.0, min(float(x1), W - 1))
    y1c = max(0.0, min(float(y1), H - 1))
    x2c = max(0.0, min(float(x2), W - 1))
    y2c = max(0.0, min(float(y2), H - 1))
    if x2c < x1c:
        x1c, x2c = x2c, x1c
    if y2c < y1c:
        y1c, y2c = y2c, y1c
    cx = ((x1c + x2c) / 2.0) / W
    cy = ((y1c + y2c) / 2.0) / H
    w = (x2c - x1c) / W
    h = (y2c - y1c) / H
    # avoid zero-size boxes
    w = max(w, 1e-6)
    h = max(h, 1e-6)
    return cx, cy, w, h


def write_label_file(out_path: Path, yolo_lines: List[str]):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for line in yolo_lines:
            f.write(line + "\n")


def split_records(records: List[Record], train: float, val: float, seed: int) -> tuple[
    List[Record], List[Record], List[Record]]:
    assert 0.0 < train < 1.0 and 0.0 <= val < 1.0 and train + val < 1.0
    test = 1.0 - train - val
    rng = random.Random(seed)
    idx = list(range(len(records)))
    rng.shuffle(idx)
    n = len(idx)
    n_train = int(round(train * n))
    n_val = int(round(val * n))
    train_idx = idx[:n_train]
    val_idx = idx[n_train:n_train + n_val]
    test_idx = idx[n_train + n_val:]

    def sel(ids):
        return [records[i] for i in ids]

    return sel(train_idx), sel(val_idx), sel(test_idx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source_root", type=Path, required=True,
                    help="Root directory containing DeepPCB files (recursively)")
    ap.add_argument("--out_root", type=Path, required=True,
                    help="Output root for YOLO dataset (will be created)")
    ap.add_argument("--train", type=float, default=0.8)
    ap.add_argument("--val", type=float, default=0.1)
    ap.add_argument("--test", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--names", type=str, default="open,short,mousebite,spur,copper,pin-hole",
                    help="Comma-separated class names in order (len=6)")
    args = ap.parse_args()

    # sanity on splits
    total = args.train + args.val + args.test
    if abs(total - 1.0) > 1e-6:
        raise SystemExit("--train + --val + --test must sum to 1.0")

    # prepare names & mapping
    names = [s.strip() for s in args.names.split(",") if s.strip()]
    if len(names) != 6:
        raise SystemExit("--names must have exactly 6 comma-separated items")
    # DeepPCB labels are 1..6; map to YOLO indices 0..5 by (id-1) matching this 'names' order

    # discover records
    records = find_all_records(args.source_root)
    if not records:
        raise SystemExit("No DeepPCB-style records found. Check --source_root")

    # split
    tr, va, te = split_records(records, args.train, args.val, args.seed)
    print(f"[INFO] Split sizes: train={len(tr)} val={len(va)} test={len(te)} (total={len(records)})")

    # create tree
    for split in ["train", "val", "test"]:
        (args.out_root / split / "images").mkdir(parents=True, exist_ok=True)
        (args.out_root / split / "labels").mkdir(parents=True, exist_ok=True)

    # pairs.csv for later composite generation (keeps *all* records with their split)
    with open(args.out_root / "pairs.csv", "w", newline="", encoding="utf-8") as fcsv:
        w = csv.writer(fcsv)
        w.writerow(["split", "test_img", "template_img", "anno_file"])  # header
        for split_name, subset in [("train", tr), ("val", va), ("test", te)]:
            for r in subset:
                w.writerow([split_name, str(r.test_img), str(r.template_img), str(r.anno_file)])

    # helper to process one split
    def process_subset(subset: List[Record], split_name: str):
        for r in subset:
            # copy image
            dst_img = args.out_root / split_name / "images" / r.test_img.name
            if not dst_img.exists():
                shutil.copy2(r.test_img, dst_img)

            # read size (works for grayscale or color)
            img = cv2.imread(str(r.test_img), cv2.IMREAD_UNCHANGED)
            if img is None:
                print(f"[WARN] Could not read image: {r.test_img}")
                H, W = 640, 640
            else:
                if img.ndim == 2:
                    H, W = img.shape
                else:
                    H, W = img.shape[:2]

            # parse annotations → YOLO txt
            yolo_lines: List[str] = []
            with open(r.anno_file, "r", encoding="utf-8", errors="ignore") as fa:
                for line in fa:
                    parsed = parse_ann_line(line)
                    if not parsed:
                        continue
                    x1, y1, x2, y2, cls_id = parsed
                    if cls_id <= 0 or cls_id > 6:
                        continue  # skip background / invalid
                    yolo_cls = cls_id - 1  # 0..5
                    cx, cy, w, h = to_yolo_bbox(x1, y1, x2, y2, W, H)
                    yolo_lines.append(f"{yolo_cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

            # write label file (empty file if no objects)
            dst_lbl = args.out_root / split_name / "labels" / (r.test_img.stem + ".txt")
            write_label_file(dst_lbl, yolo_lines)

    process_subset(tr, "train")
    process_subset(va, "val")
    process_subset(te, "test")

    # write data.yaml
    yaml_path = args.out_root / "data.yaml"
    yaml_text = (
        "# Auto-generated by 02_convert_to_yolo.py\n"
        f"path: '{args.out_root.resolve()}'\n"
        "train: train/images\n"
        "val: val/images\n"
        "test: test/images\n"
        f"nc: 6\n"
        f"names: {json.dumps(names)}\n"
    )
    with open(yaml_path, "w", encoding="utf-8") as fy:
        fy.write(yaml_text)

    # also stash a mapping json for reference
    with open(args.out_root / "class_map.json", "w", encoding="utf-8") as fj:
        json.dump({"deeppcb_id_to_name": DEEPPCB_ID_TO_NAME, "yolo_names": names}, fj, indent=2)

    print(f"[OK] Wrote YOLO dataset to: {args.out_root}")
    print(f"      data.yaml with names={names}")


if __name__ == "__main__":
    main()
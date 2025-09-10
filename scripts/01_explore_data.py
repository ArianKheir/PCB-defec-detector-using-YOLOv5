#!/usr/bin/env python3
"""
DeepPCB quick EDA and visual sanity checks.

What it does
------------
1) Crawls a DeepPCB-style source tree to discover triples:
   (tested image *_test.jpg, template image *_temp.jpg, annotation *.txt)
2) Parses annotation lines of the form: x1,y1,x2,y2,type
   - (x1,y1) = top-left, (x2,y2) = bottom-right, type in {1..6}
3) Builds class histograms, basic stats, and a pairs index (CSV)
4) Saves a bar chart of class distribution and a few visualization images

Usage
-----
python scripts/01_explore_data.py \
  --source_root data/source/deeppcb \
  --out_dir data/source/deeppcb_report \
  --num_examples 12

Notes
-----
- Robust to files nested in subfolders; searches recursively for *_test.jpg
- Saves pairs.csv for later steps (e.g., composite generation)
"""
from __future__ import annotations
import argparse
import csv
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
import re

import cv2
import matplotlib.pyplot as plt
import numpy as np

# Canonical DeepPCB class map (type IDs 1..6)
DEEPPCB_ID_TO_NAME = {
    1: "open",
    2: "short",
    3: "mousebite",
    4: "spur",
    5: "copper",        # "spurious copper" in paper, often shortened to "copper"
    6: "pin-hole",
}
N_CLASSES = 6

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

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


def parse_ann_line(line: str) -> tuple[float, float, float, float, int] | None:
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

    if cls <= 0 or cls > N_CLASSES:
        return None

    return x1, y1, x2, y2, cls


def load_objects(anno_path: Path) -> list[tuple[float, float, float, float, int]]:
    objs = []
    with open(anno_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parsed = parse_ann_line(line)
            if not parsed:
                continue
            x1, y1, x2, y2, cls = parsed
            if cls <= 0 or cls > N_CLASSES:
                # Ignore background or out-of-range labels
                continue
            objs.append((x1, y1, x2, y2, cls))
    return objs


def draw_boxes(img_bgr: np.ndarray, boxes, thickness: int = 2):
    # Fixed palette for readability
    palette = [
        (0, 165, 255),  # open - orange
        (0, 255, 255),  # short - yellow
        (0, 255, 0),    # mousebite - green
        (255, 0, 0),    # spur - blue
        (255, 0, 255),  # copper - magenta
        (0, 0, 255),    # pin-hole - red
    ]
    out = img_bgr.copy()
    for (x1, y1, x2, y2, cls) in boxes:
        color = palette[(cls - 1) % len(palette)]
        pt1, pt2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(out, pt1, pt2, color, thickness)
        label = DEEPPCB_ID_TO_NAME.get(cls, str(cls))
        ((tw, th), _) = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        y = max(pt1[1] - 5, th + 2)
        cv2.rectangle(out, (pt1[0], y - th - 4), (pt1[0] + tw + 6, y + 2), color, -1)
        cv2.putText(out, label, (pt1[0] + 3, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source_root", type=Path, required=True,
                    help="Root directory containing DeepPCB files (recursively)")
    ap.add_argument("--out_dir", type=Path, required=True,
                    help="Where to write charts, samples, and pairs.csv")
    ap.add_argument("--num_examples", type=int, default=12,
                    help="How many labeled examples to visualize")
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "examples").mkdir(parents=True, exist_ok=True)

    records = find_all_records(args.source_root)
    if not records:
        raise SystemExit("No DeepPCB-style records found. Check --source_root")

    # Save pairs index for later steps
    with open(args.out_dir / "pairs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["test_img", "template_img", "anno_file"])  # header
        for r in records:
            w.writerow([str(r.test_img), str(r.template_img), str(r.anno_file)])

    # Class histogram
    counter = Counter()
    per_image_counts = []

    # Random sample a few to visualize
    rng = random.Random(args.seed)
    sample_records = rng.sample(records, k=min(args.num_examples, len(records)))

    for r in records:
        objs = load_objects(r.anno_file)
        per_image_counts.append(len(objs))
        for *_, cls in objs:
            counter[cls] += 1

    # Bar chart for class distribution
    names_in_order = [DEEPPCB_ID_TO_NAME[i] for i in range(1, N_CLASSES + 1)]
    counts_in_order = [counter.get(i, 0) for i in range(1, N_CLASSES + 1)]

    plt.figure(figsize=(8, 4))
    plt.title("DeepPCB class distribution (instances)")
    plt.bar(names_in_order, counts_in_order)
    plt.ylabel("count")
    plt.tight_layout()
    plt.savefig(args.out_dir / "class_distribution.png", dpi=200)
    plt.close()

    # Basic stats file
    with open(args.out_dir / "stats.txt", "w", encoding="utf-8") as f:
        f.write(f"Total records (pairs): {len(records)}\n")
        f.write("Instances per class:\n")
        for name, cnt in zip(names_in_order, counts_in_order):
            f.write(f"  {name:12s}: {cnt}\n")
        arr = np.array(per_image_counts, dtype=np.int32)
        f.write("\nObjects per image:\n")
        f.write(f"  mean={arr.mean():.2f}, std={arr.std():.2f}, min={arr.min()}, max={arr.max()}\n")

    # Visual examples
    for i, r in enumerate(sample_records, start=1):
        img = cv2.imread(str(r.test_img), cv2.IMREAD_COLOR)
        if img is None:
            print(f"[WARN] Could not read image: {r.test_img}")
            continue
        boxes = load_objects(r.anno_file)
        vis = draw_boxes(img, boxes)
        out_path = args.out_dir / "examples" / f"sample_{i:02d}.jpg"
        cv2.imwrite(str(out_path), vis)

    print(f"[OK] Wrote: {args.out_dir}/class_distribution.png, stats.txt, examples/, pairs.csv")


if __name__ == "__main__":
    main()
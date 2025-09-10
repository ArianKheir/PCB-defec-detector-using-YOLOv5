#!/usr/bin/env python3
"""
Extract DeepPCB files from a cloned repo's PCBData/ tree into a flat folder.

- Input:  a local clone of https://github.com/tangsanli5201/DeepPCB (has PCBData/)
- Output: data/source/deeppcb/ with triples:
          <id>_test.<ext>, <id>_temp.<ext>, <id>.txt
- Also writes pairs_from_repo.csv with source/destination bookkeeping.

Usage:
  python scripts/00_pull_deeppcb_from_repo.py \
      --repo_dir external/DeepPCB \
      --out_dir data/source/deeppcb \
      --mode copy    # or: symlink
"""

from __future__ import annotations
import argparse
from pathlib import Path
import re
import shutil
from collections import defaultdict
from tqdm import tqdm

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

def find_triples(pcbdata_dir: Path):
    """
    Scan PCBData/ recursively and collect:
      tests_by_id[id] = path/to/<id>_test.<ext>
      temps_by_id[id] = path/to/<id>_temp.<ext>
      ann_by_id[id]   = path/to/<id>.txt
    """
    tests_by_id = {}
    temps_by_id = {}
    ann_by_id   = {}

    # Walk all files once
    for p in pcbdata_dir.rglob("*"):
        if not p.is_file():
            continue
        stem = p.stem
        ext = p.suffix.lower()

        # annotations
        if ext == ".txt":
            # e.g., "00041000.txt" → id = "00041000"
            ann_by_id[stem] = p
            continue

        # images
        if ext not in IMG_EXTS:
            continue

        # match *_test or *_temp
        m = re.match(r"^(?P<id>.+)_(test|temp)$", stem)
        if not m:
            continue
        base_id = m.group("id")
        if stem.endswith("_test"):
            tests_by_id[base_id] = p
        elif stem.endswith("_temp"):
            temps_by_id[base_id] = p

    # intersect ids that have all three parts
    ids = sorted(set(tests_by_id) & set(temps_by_id) & set(ann_by_id))
    return ids, tests_by_id, temps_by_id, ann_by_id


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def copy_or_link(src: Path, dst: Path, mode: str):
    ensure_dir(dst.parent)
    if mode == "symlink":
        # replace if exists
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        dst.symlink_to(src.resolve())
    else:
        # copy
        shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo_dir", type=Path, required=True,
                    help="Path to the cloned DeepPCB repo (expects PCBData/ inside)")
    ap.add_argument("--out_dir", type=Path, required=True,
                    help="Destination flat folder: e.g., data/source/deeppcb")
    ap.add_argument("--mode", choices=["copy", "symlink"], default="copy",
                    help="copy files (default) or create symlinks to save disk")
    args = ap.parse_args()

    pcbdata_dir = args.repo_dir / "PCBData"
    if not pcbdata_dir.exists():
        raise SystemExit(f"ERROR: {pcbdata_dir} not found. Did you clone the repo correctly?")

    ids, tests_by_id, temps_by_id, ann_by_id = find_triples(pcbdata_dir)
    if not ids:
        raise SystemExit(
            "No complete <id>_test / <id>_temp / <id>.txt triples were found under PCBData/.\n"
            "Please ensure you've cloned the full repo and not a shallow download."
        )

    ensure_dir(args.out_dir)
    # write a small manifest
    manifest = args.out_dir / "pairs_from_repo.csv"
    with manifest.open("w", encoding="utf-8") as f:
        f.write("id,src_test,src_temp,src_txt,dst_test,dst_temp,dst_txt\n")

    n_ok = 0
    for id_ in tqdm(ids, desc="Extracting DeepPCB", unit="pair"):
        src_test = tests_by_id[id_]
        src_temp = temps_by_id[id_]
        src_txt  = ann_by_id[id_]

        dst_test = args.out_dir / f"{id_}_test{src_test.suffix.lower()}"
        dst_temp = args.out_dir / f"{id_}_temp{src_temp.suffix.lower()}"
        dst_txt  = args.out_dir / f"{id_}.txt"

        copy_or_link(src_test, dst_test, args.mode)
        copy_or_link(src_temp, dst_temp, args.mode)
        copy_or_link(src_txt,  dst_txt,  args.mode)

        with manifest.open("a", encoding="utf-8") as f:
            f.write(f"{id_},{src_test},{src_temp},{src_txt},{dst_test},{dst_temp},{dst_txt}\n")
        n_ok += 1

    print(f"[OK] Wrote {n_ok} triples to {args.out_dir}")
    print(f"[OK] Manifest: {manifest}")
    print("Next: run your EDA/convert scripts pointing --source_root to this out_dir.")


if __name__ == "__main__":
    main()

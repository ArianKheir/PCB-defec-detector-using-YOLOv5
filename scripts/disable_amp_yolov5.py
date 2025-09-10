# scripts/disable_amp_yolov5.py
# Disables AMP/autocast in YOLOv5 (train.py and models/common.py) to avoid NaNs with newer Torch/cu128.
# Makes .bak backups next to the original files.

from pathlib import Path

def patch_file(p: Path):
    txt = p.read_text(encoding="utf-8", errors="ignore")
    orig = txt

    # Ensure nullcontext import
    if "from contextlib import nullcontext" not in txt:
        txt = "from contextlib import nullcontext\n" + txt

    # Replace various autocast patterns with no-op context manager
    txt = txt.replace("with torch.cuda.amp.autocast(amp):", "with nullcontext():")
    txt = txt.replace("with amp.autocast(autocast):", "with nullcontext():")
    txt = txt.replace("with amp.autocast(enabled):", "with nullcontext():")
    txt = txt.replace("with amp.autocast():", "with nullcontext():")

    # Force GradScaler off
    txt = txt.replace("torch.cuda.amp.GradScaler(enabled=amp)",
                      "torch.cuda.amp.GradScaler(enabled=False)")
    txt = txt.replace("torch.cuda.amp.GradScaler(enabled = amp)",
                      "torch.cuda.amp.GradScaler(enabled=False)")

    if txt != orig:
        p.with_suffix(p.suffix + ".bak").write_text(orig, encoding="utf-8")
        p.write_text(txt, encoding="utf-8")
        print(f"[OK] Patched {p}")
    else:
        print(f"[i] No changes needed in {p}")

def main():
    yolov5 = Path(r"C:\Users\Lenovo\Desktop\PCB\yolov5")
    files = [
        yolov5 / "train.py",
        yolov5 / "models" / "common.py",
    ]
    for f in files:
        if not f.exists():
            print(f"[WARN] Missing {f}")
        else:
            patch_file(f)

if __name__ == "__main__":
    main()

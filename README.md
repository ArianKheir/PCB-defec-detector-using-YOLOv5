# PCB Defect Detection (YOLOv5 + DeepPCB)

Detects six PCB defect types using [YOLOv5](https://github.com/ultralytics/yolov5) trained on the **DeepPCB** dataset.

**Classes:** `open`, `short`, `mousebite`, `spur`, `copper`, `pin-hole`.

---

## Features
- End‑to‑end, reproducible pipeline: dataset extraction → EDA → YOLO conversion → training → evaluation.
- Optional **template‑aware composites** (Test, Template, AbsDiff) for stronger signal while staying YOLO‑compatible.
- Clean scripts with Windows/Linux paths in mind; deterministic splits with a fixed seed.

---

## Repo Layout
```
.
├─ scripts/                       # Automation & data prep
│  ├─ 00_pull_deeppcb_from_repo.py
│  ├─ 01_explore_data.py
│  ├─ 02_convert_to_yolo.py
│  ├─ 03_make_composites.py
│  ├─ disable_amp_yolov5.py
│  └─ test.py
├─ data/
│  ├─ source/                     # Raw DeepPCB (after extraction)
│  ├─ baseline/                   # YOLO-ready dataset
│  └─ enhanced/                   # Composite dataset
├─ demp.py                        # For infere
├─ best.pt                        # wieghts after training 
└─ results/                       # Plots & metrics (examples included)
```
The `scripts/` folder in this package contains exact versions used for this project.

---

## Environment
- Python 3.10/3.11
- PyTorch + CUDA (≥ 11.8 recommended)
- GPU: 4 GB VRAM works for `yolov5s`

```bash
git clone https://github.com/ultralytics/yolov5.git
cd yolov5
pip install -r requirements.txt
# If you hit AMP/NaN issues on newer Torch/CUDA:
python ../scripts/disable_amp_yolov5.py
```

---

## 1) Get DeepPCB
Clone the official dataset repo and extract the **(test, template, annotation)** triples into a flat folder:
```bash
python scripts/00_pull_deeppcb_from_repo.py   --repo_dir external/DeepPCB   --out_dir data/source/deeppcb   --mode copy      # or symlink
```
This writes `data/source/deeppcb/` and a `pairs_from_repo.csv` manifest.

---

## 2) Quick EDA
```bash
python scripts/01_explore_data.py   --source_root data/source/deeppcb   --out_dir data/source/deeppcb_report
```
Outputs: `class_distribution.png`, `stats.txt`, labelled examples, and `pairs.csv` for the next step.

---

## 3) Convert to YOLOv5 Format
```bash
python scripts/02_convert_to_yolo.py   --source_root data/source/deeppcb   --out_root data/baseline   --train 0.8 --val 0.1 --test 0.1   --names "open,short,mousebite,spur,copper,pin-hole"   --seed 1337
```
Creates:
```
data/baseline/
  data.yaml
  train/{images,labels}
  val/{images,labels}
  test/{images,labels}
  pairs.csv
  class_map.json
```

---

## (Optional) 4) Template‑Aware Composites
Build 3‑channel composites: **[Test, Template, |Test–Template|]** and reuse the same labels.
```bash
python scripts/03_make_composites.py   --pairs_csv data/baseline/pairs.csv   --baseline_root data/baseline   --enhanced_root data/enhanced   --img_size 640
```
Then train against `data/enhanced/data.yaml` instead of the baseline YAML.

---

## 5) Training
**Baseline (Model A):**
```bash
python train.py --img 640 --batch 32 --epochs 300   --data ../data/baseline/data.yaml   --weights yolov5s.pt   --hyp hyp.yaml   --name pcb_baseline
```

**Template‑Aware (Model B):**
```bash
python train.py --img 640 --batch 32 --epochs 300   --data ../data/enhanced/data.yaml   --weights yolov5s.pt   --hyp hyp.yaml   --name pcb_enhanced
```

> Tip: put the following into `hyp.yaml`:

```yaml
# training hyperparameters
lr0: 0.01
lrf: 0.01
momentum: 0.937
weight_decay: 0.0005
warmup_epochs: 3.0
warmup_momentum: 0.8
warmup_bias_lr: 0.1
box: 0.05
cls: 0.5
cls_pw: 1.0
obj: 1.0
obj_pw: 1.0
iou_t: 0.20
anchor_t: 4.0
fl_gamma: 0.0
hsv_h: 0.015
hsv_s: 0.7
hsv_v: 0.4
degrees: 0.0
translate: 0.1
scale: 0.5
shear: 0.0
perspective: 0.0
flipud: 0.0
fliplr: 0.5
mosaic: 1.0
mixup: 0.0

# evaluation-time thresholds (val/test)
conf_thres: 0.001
iou_thres: 0.45
copy_paste: 0.0
```

---

## 6) Evaluation
Run on the *test* split:
```bash
python val.py   --weights runs/train/pcb_baseline2/weights/best.pt   --data ../data/baseline/data.yaml   --task test   --conf-thres 0.001   --iou-thres 0.3   --verbose
```

### Test Metrics (example model)
| Class | P | R | mAP@0.5 | mAP@0.5:0.95 |
|---|---:|---:|---:|---:|
| open | 0.941 | 0.984 | 0.987 | 0.546 |
| short | 0.963 | 0.844 | 0.907 | 0.407 |
| mousebite | 0.919 | 0.934 | 0.956 | 0.473 |
| spur | 0.937 | 0.910 | 0.932 | 0.412 |
| copper | 0.986 | 0.974 | 0.972 | 0.527 |
| pin-hole | 0.974 | 0.961 | 0.987 | 0.466 |
| **Overall** | **0.954** | **0.935** | **0.957** | **0.472** |

---

## Plots (examples)
- Confusion Matrix  
  ![confusion_matrix](results/confusion_matrix.png)

- Precision–Recall Curve  
  ![pr_curve](results/PR_curve.png)

- Precision / Recall / F1 vs Confidence  
  ![p_curve](results/P_curve.png)  
  ![r_curve](results/R_curve.png)  
  ![f1_curve](results/F1_curve.png)

- Label Distribution  
  ![labels](results/labels.jpg)  
  ![labels_correlogram](results/labels_correlogram.jpg)

---

## Sanity Checks & Troubleshooting
- **Validate labels**:
  ```bash
  python scripts/test.py
  ```
- **AMP NaNs on new Torch/CUDA**: disable autocast/GradScaler in YOLOv5 with:
  ```bash
  python scripts/disable_amp_yolov5.py
  ```
- **Mixed image sizes**: the converters read actual `H×W` per image and normalize accordingly.

---

## Reproducibility
- Fixed random seed for dataset splits (`--seed 1337`).
- Scripted data prep.
- Include `results/` samples and `results.csv` (if produced) for tracking.

---



---

## 7) Interactive Demo (Gradio)
Run a local web app that takes a **Test/Defective** image and its **Template**, builds the
three-channel composite `[test_gray, template_gray, absdiff]`, and runs your trained
template-aware YOLOv5 model to visualize detections.

```bash
pip install gradio
python demo.py --weights yolov5/runs/train/pcb_template_composite/weights/best.pt --imgsz 640
```

**Notes**
- The demo resizes the template to match the test image if needed, then computes the absolute
  difference channel before inference.
- It loads your custom YOLOv5 weights via `torch.hub.load(..., 'custom', path=...)` and serves a Gradio UI in the browser.


## Acknowledgements
- [DeepPCB Dataset](https://github.com/tangsanli5201/DeepPCB)
- [YOLOv5 by Ultralytics](https://github.com/ultralytics/yolov5)

---

## License
This repository integrates third‑party code and datasets under their respective licenses. DeepPCB is for academic use. YOLOv5 is under the GPL‑3.0 license.

---

## Author

Arian Kheirandish

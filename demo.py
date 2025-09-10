#!/usr/bin/env python3
"""
Minimal Gradio demo for Template-Aware Inference.

- Accepts two images: (Defective/Test) and (Template)
- Builds the 3-channel composite [test_gray, template_gray, absdiff]
- Runs detections using your trained template-aware YOLOv5 model

Usage
-----
python scripts/05_demo.py --weights yolov5/runs/train/pcb_template_composite/weights/best.pt --imgsz 640
"""
from __future__ import annotations
import argparse
import numpy as np
import cv2
from PIL import Image
import gradio as gr
import torch


def build_composite(test_img: Image.Image, templ_img: Image.Image, imgsz: int) -> np.ndarray:
    t = cv2.cvtColor(np.array(test_img), cv2.COLOR_RGB2GRAY)
    r = cv2.cvtColor(np.array(templ_img), cv2.COLOR_RGB2GRAY)
    # Resize template to match test if needed
    if r.shape != t.shape:
        r = cv2.resize(r, (t.shape[1], t.shape[0]), interpolation=cv2.INTER_AREA)
    if imgsz and imgsz > 0:
        t = cv2.resize(t, (imgsz, imgsz), interpolation=cv2.INTER_AREA)
        r = cv2.resize(r, (imgsz, imgsz), interpolation=cv2.INTER_AREA)
    d = cv2.absdiff(t, r)
    comp = np.dstack([t, r, d]).astype(np.uint8)
    return comp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', type=str, default='yolov5/runs/train/pcb_template_composite/weights/best.pt',
                    help='Path to trained weights (.pt) for template-aware model')
    ap.add_argument('--imgsz', type=int, default=640, help='Inference image size (square)')
    args = ap.parse_args()

    # Load custom YOLOv5 model
    model = torch.hub.load('ultralytics/yolov5', 'custom', path=args.weights)

    def infer(test_img: Image.Image, templ_img: Image.Image):
        if test_img is None or templ_img is None:
            return None
        comp = build_composite(test_img, templ_img, imgsz=args.imgsz)
        results = model(comp, size=args.imgsz)
        # results.render() returns list of BGR images
        out = results.render()[0][:, :, ::-1]  # BGR->RGB
        return Image.fromarray(out)

    iface = gr.Interface(
        fn=infer,
        inputs=[
            gr.Image(type='pil', label='Defective / Test Image'),
            gr.Image(type='pil', label='Template Image'),
        ],
        outputs=gr.Image(type='pil', label='Detections'),
        title='PCB Defect Inspector — Template Aware',
        description='Provide a defective/test PCB image and its aligned template; the app builds a [test, template, absdiff] composite and runs YOLOv5.',
    )

    iface.launch()


if __name__ == '__main__':
    main()

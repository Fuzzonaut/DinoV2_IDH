"""Export the segmentation network and the DINOv2 encoder to ONNX for the app (app_model/).

Usage:
    python export_onnx.py                      # -> app_model/segmenter.onnx (~19 MB), app_model/encoder.onnx (~88 MB)

Each export is checked against PyTorch on random input (max abs difference printed).
The patient-level classifier is written by train_final.py (app_model/pipeline.json).
"""

import argparse
from pathlib import Path

import torch

from idh.config import ExtractionConfig
from idh.features import load_encoder
from idh.onnx_export import export_encoder, export_segmenter
from idh.segmentation import load_pretrained


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", default="app_model")
    args = p.parse_args()
    out = Path(args.out_dir)
    cpu = torch.device("cpu")

    error = export_segmenter(load_pretrained(cpu), out / "segmenter.onnx")
    print(f"segmenter.onnx  max |onnx - torch| = {error:.2e}")
    error = export_encoder(load_encoder(ExtractionConfig(), cpu), out / "encoder.onnx")
    print(f"encoder.onnx    max |onnx - torch| = {error:.2e}")
    for f in sorted(out.glob("*.onnx")):
        print(f"  {f.name}: {f.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()

"""Build the static web gallery (web/) for a free Hugging Face static Space.

Usage:
    python export_web.py --patients UCSF-PDGM-0234 UCSF-PDGM-0298 ...

Every listed patient (held-out test set) is run through the deployed ONNX pipeline (idh.onnx_pipeline, the same
code as app.py). For each one the gallery stores an axial slice strip through the tumour (FLAIR, T1c and the
predicted mask as separate sprites), the three scores, tumour volumes and the Dice against the expert mask.
The meta-model weights go into gallery.json, so the page can recompute the imaging + age score for any age.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from idh.classifier import _logit
from idh.onnx_pipeline import TumourIDHPipeline
from idh.segmentation import dice
from idh.tumour import load_canonical

FRAME = 220
MAX_FRAMES = 20
COLOURS = {1: (242, 191, 26, 150), 2: (38, 153, 242, 115), 4: (230, 38, 51, 170)}  # necrosis, oedema, enhancing


def square_crop(brain):
    xs, ys = np.flatnonzero(brain.any(axis=(1, 2))), np.flatnonzero(brain.any(axis=(0, 2)))
    side = max(xs[-1] - xs[0], ys[-1] - ys[0]) + 9
    cx, cy = (xs[0] + xs[-1]) // 2, (ys[0] + ys[-1]) // 2
    return cx - side // 2, cy - side // 2, side


def frame(volume, z, crop, high, mode="L"):
    x0, y0, side = crop
    padded = np.zeros((side, side), dtype=volume.dtype)
    xa, ya = max(0, x0), max(0, y0)
    xb, yb = min(volume.shape[0], x0 + side), min(volume.shape[1], y0 + side)
    padded[xa - x0:xb - x0, ya - y0:yb - y0] = volume[xa:xb, ya:yb, z]
    view = np.rot90(padded)  # same orientation as app.py
    if mode == "L":
        img = Image.fromarray((np.clip(view / high, 0, 1) * 255).astype(np.uint8), "L")
        return img.resize((FRAME, FRAME), Image.BILINEAR)
    rgba = np.zeros(view.shape + (4,), dtype=np.uint8)
    for label, colour in COLOURS.items():
        rgba[view == label] = colour
    return Image.fromarray(rgba, "RGBA").resize((FRAME, FRAME), Image.NEAREST)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--patients", nargs="+", required=True)
    p.add_argument("--cohort", default="data/cohort.csv")
    p.add_argument("--model-dir", default="app_model")
    p.add_argument("--out-dir", default="web")
    args = p.parse_args()
    out = Path(args.out_dir)
    (out / "img").mkdir(parents=True, exist_ok=True)

    pipe = TumourIDHPipeline(args.model_dir)
    spec = pipe.spec
    cohort = pd.read_csv(args.cohort, dtype={"patient_id": str}).set_index("patient_id")
    patients = []
    for pid in args.patients:
        row = cohort.loc[pid]
        if row["split"] != "test":
            raise SystemExit(f"{pid} is not a test patient.")
        paths = {m: row[m] for m in ("FLAIR", "T1", "T1c", "T2")}
        r = pipe.predict(paths, age=float(row["age"]))
        mask, arrays = r["mask"], r["arrays"]
        _, expert = load_canonical(row["seg"], np.uint8)

        brain = np.logical_or.reduce([np.abs(a) > 1e-8 for a in arrays.values()])
        crop = square_crop(brain)
        area = (mask > 0).sum(axis=(0, 1))
        zs = np.flatnonzero(area > 0)
        z_lo, z_hi = max(0, zs[0] - 3), min(mask.shape[2] - 1, zs[-1] + 3)
        frames = np.unique(np.linspace(z_lo, z_hi, min(MAX_FRAMES, z_hi - z_lo + 1)).round().astype(int))
        default = int(np.argmin(np.abs(frames - int(np.argmax(area)))))
        for name, volume, mode in (("flair", arrays["FLAIR"], "L"), ("t1c", arrays["T1c"], "L"), ("mask", mask, "RGBA")):
            high = np.percentile(volume[volume > 0], 99.5) if mode == "L" else 1
            strip = Image.new(mode, (FRAME * len(frames), FRAME))
            for i, z in enumerate(frames):
                strip.paste(frame(volume, int(z), crop, high, mode), (i * FRAME, 0))
            if mode == "L":
                strip.save(out / "img" / f"{pid}_{name}.jpg", quality=82, optimize=True)
            else:
                strip.save(out / "img" / f"{pid}_{name}.png", optimize=True)

        base = r["base_scores"]
        patients.append({
            "id": pid, "label": int(row["label"]), "age": float(row["age"]), "sex": str(row["sex"]),
            "grade": int(row["grade"]), "logits": [float(_logit(base[n])) for n in spec["image_bases"]],
            "base_scores": {k: float(v) for k, v in base.items()},
            "image_score": r["image_score"], "age_score": r["age_score"], "combined_score": r["combined_score"],
            "volumes_ml": {k: round(v, 1) for k, v in r["volumes_ml"].items()},
            "dice_wt": round(dice(mask, expert)["WT"], 3), "tumour_slices": int(len(r["slice_indices"])),
            "frames": len(frames), "default_frame": default,
            "img": {"flair": f"img/{pid}_flair.jpg", "t1c": f"img/{pid}_t1c.jpg", "mask": f"img/{pid}_mask.png"},
        })
        print(f"{pid}  label {row['label']}  age {row['age']:.0f}  combined {r['combined_score']:.3f}  "
              f"image {r['image_score']:.3f}  age-only {r['age_score']:.3f}  dice {patients[-1]['dice_wt']:.3f}")

    models = spec["models"]
    gallery = {"thresholds": spec["thresholds"], "image_bases": spec["image_bases"],
               "combined": {k: models["combined"][k] for k in ("mean", "scale", "coef", "intercept")},
               "age": {k: models["age"][k] for k in ("mean", "scale", "coef", "intercept")},
               "frame_px": FRAME, "patients": patients}
    (out / "gallery.json").write_text(json.dumps(gallery, indent=1))
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"Wrote {out}/ ({len(patients)} patients, {size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

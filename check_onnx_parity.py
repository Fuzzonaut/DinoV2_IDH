"""Check that the app's PyTorch-free ONNX pipeline reproduces the training pipeline on real patients.

Usage:
    python check_onnx_parity.py --n 5

For each patient: Dice between the ONNX mask and the mask used in training (data/pred_masks), cosine
similarity between the ONNX tumour features and the cached training features, and (if app_model/pipeline.json
exists) the difference between the app's score and the score from the cached features.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from idh.classifier import score_patient
from idh.features import read_npz
from idh.onnx_pipeline import TumourIDHPipeline, load_volumes
from idh.segmentation import dice
from idh.tumour import load_canonical, tumour_descriptors


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cohort", default="data/cohort.csv")
    p.add_argument("--features", default="features_tumour_pred")
    p.add_argument("--masks-dir", default="data/pred_masks")
    p.add_argument("--model-dir", default="app_model")
    p.add_argument("--n", type=int, default=5)
    args = p.parse_args()

    pipe = TumourIDHPipeline(args.model_dir)
    has_classifier = "models" in pipe.spec
    cohort = pd.read_csv(args.cohort, dtype={"patient_id": str})
    rows = []
    for row in cohort.head(args.n).to_dict("records"):
        paths = {m: row[m] for m in ("FLAIR", "T1", "T1c", "T2")}
        reference, arrays = load_volumes(paths)
        mask = pipe.segment(reference, arrays)
        _, trained_mask = load_canonical(Path(args.masks_dir) / f"{row['patient_id']}.nii.gz", np.uint8)
        cls, _, _, _ = pipe.encode(reference, arrays, trained_mask)  # same mask -> isolates the encoder path
        cached = read_npz(Path(args.features) / "features" / f"{row['patient_id']}.npz")["cls_features"]
        cosine = (cls * cached).sum(1) / (np.linalg.norm(cls, axis=1) * np.linalg.norm(cached, axis=1))
        result = {"patient_id": row["patient_id"], "mask_dice_WT": dice(mask, trained_mask)["WT"],
                  "n_slices": len(cls), "n_slices_cached": len(cached), "min_cosine": float(cosine.min())}
        if has_classifier:
            app = pipe.predict(paths, age=row["age"])
            ref = score_patient(pipe.spec, cached, tumour_descriptors(paths, trained_mask), row["age"])
            result["app_score"], result["training_score"] = app["score"], ref["score"]
        rows.append(result)
        print(result)
    table = pd.DataFrame(rows)
    print(table.describe().loc[["mean", "min", "max"]].round(4).to_string())


if __name__ == "__main__":
    main()

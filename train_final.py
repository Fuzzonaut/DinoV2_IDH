"""v3 step D: fit the deployable model on all development patients, score the test set once, write app_model/.

Usage:
    python train_final.py --features features_tumour_pred --cv-results results/v2

The deployable model is the nested stack evaluated by run_cv.py ("Image stack" and "Image stack + age"):
  base models  descriptors -> logistic regression;  pooled tumour DINOv2 (no MIL) -> logistic regression
  meta models  image  = logistic([logit(base scores)])           (imaging only)
               combined = logistic([logit(base scores), age])   (imaging + age, the headline model)
Bases are refitted on all 420 development patients; the meta models are fitted on their 5-fold
out-of-fold scores. Thresholds come from run_cv.py's pooled out-of-fold predictions (never from test).
Writes app_model/pipeline.json, app_model/samples.json and results/v2/final_test.json.
"""

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from idh.classifier import linear_to_spec, score_patient
from idh.config import DATASET_REPO, DATASET_REVISION, CVConfig, TumourConfig
from idh.cv import _logit, make_tabular_model, pooled_table
from idh.features import load_features, load_manifest, read_npz
from idh.metrics import bootstrap_auroc_ci, summarize
from idh.utils import read_json, write_json

BASES = ("descriptors", "pooled")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--features", default="features_tumour_pred")
    p.add_argument("--cv-results", default="results/v2")
    p.add_argument("--cohort", default="data/cohort.csv")
    p.add_argument("--image-dir", default="data/mri", help="to turn cohort paths into Hugging Face file names")
    p.add_argument("--out-dir", default="app_model")
    p.add_argument("--tag", default="")
    args = p.parse_args()
    cfg, out = CVConfig(), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest(args.features)
    dev = manifest[manifest["split"] != "test"].reset_index(drop=True)
    test = manifest[manifest["split"] == "test"].reset_index(drop=True)
    descriptors = pd.read_csv(Path(args.features) / "descriptors.csv", dtype={"patient_id": str}).set_index("patient_id")
    pooled = pooled_table(load_features(args.features, manifest))
    ages = manifest.set_index("patient_id")[["age"]].astype(float)
    tables = {"descriptors": (descriptors, list(descriptors.columns)), "pooled": (pooled, list(pooled.columns))}

    def x(name, frame):
        table, columns = tables[name]
        return table.loc[frame["patient_id"], columns].to_numpy(dtype=float)

    y = dev["label"].to_numpy()

    # --- base models: out-of-fold scores on dev (for the meta models), then refit on all of dev
    oof = np.zeros((len(dev), len(BASES)))
    for tr, ho in StratifiedKFold(5, shuffle=True, random_state=cfg.seed).split(dev, y):
        for j, name in enumerate(BASES):
            model = make_tabular_model("logreg", cfg.seed).fit(x(name, dev.iloc[tr]), y[tr])
            oof[ho, j] = model.predict_proba(x(name, dev.iloc[ho]))[:, 1]
    specs, test_base = {}, np.zeros((len(test), len(BASES)))
    for j, name in enumerate(BASES):
        model = make_tabular_model("logreg", cfg.seed).fit(x(name, dev), y)
        specs[name] = linear_to_spec(model, tables[name][1] if name == "descriptors" else None)
        test_base[:, j] = model.predict_proba(x(name, test))[:, 1]

    # --- meta models and the age reference
    dev_age, test_age = ages.loc[dev["patient_id"], "age"].to_numpy(), ages.loc[test["patient_id"], "age"].to_numpy()
    image = make_tabular_model("plain_logreg").fit(_logit(oof), y)
    combined = make_tabular_model("plain_logreg").fit(np.column_stack([_logit(oof), dev_age]), y)
    age_model = make_tabular_model("plain_logreg").fit(dev_age[:, None], y)
    specs["image"], specs["combined"], specs["age"] = (linear_to_spec(image), linear_to_spec(combined),
                                                       linear_to_spec(age_model))

    # --- thresholds from the CV out-of-fold predictions
    comparison = pd.read_csv(Path(args.cv_results) / f"model_comparison{args.tag}.csv").set_index("model")
    thresholds = {"image": float(comparison.loc["Image stack", "threshold"]),
                  "combined": float(comparison.loc["Image stack + age", "threshold"]),
                  "age": float(comparison.loc["Age only", "threshold"])}

    # --- the test set, once
    labels = test["label"].to_numpy()
    scores = {"Imaging + age (final)": combined.predict_proba(np.column_stack([_logit(test_base), test_age]))[:, 1],
              "Imaging only (final)": image.predict_proba(_logit(test_base))[:, 1],
              "Age only": age_model.predict_proba(test_age[:, None])[:, 1]}
    keys = {"Imaging + age (final)": "combined", "Imaging only (final)": "image", "Age only": "age"}
    report = {}
    for name, s in scores.items():
        m = summarize(labels, s, thresholds[keys[name]])
        m["auroc_ci"] = bootstrap_auroc_ci(labels, s, cfg.bootstrap_repeats, cfg.seed + 50000)
        report[name] = m
        print(f"  {name:<24} test AUROC {m['auroc']:.3f} ({m['auroc_ci'][0]:.3f}-{m['auroc_ci'][1]:.3f})  "
              f"sens {m['sensitivity']:.3f} ({m['tp']}/{m['tp'] + m['fn']})  spec {m['specificity']:.3f}  "
              f"bal.acc {m['balanced_accuracy']:.3f}")
    write_json(Path(args.cv_results) / f"final_test{args.tag}.json", report)
    pd.DataFrame({"patient_id": test["patient_id"], "label": labels, **scores}).to_csv(
        Path(args.cv_results) / f"final_test_predictions{args.tag}.csv", index=False)

    # --- app_model/pipeline.json
    extraction = read_json(Path(args.features) / "extraction.json")
    cv_auc = comparison["cv_auroc"]
    spec = {
        "version": 3, "image_bases": list(BASES), "models": specs, "thresholds": thresholds,
        "tumour_config": extraction.get("tumour_config", asdict(TumourConfig())),
        "encoder": {"model_id": extraction["config"]["model_id"], "revision": extraction["config"]["model_revision"]},
        "sample_source": {"repo": DATASET_REPO, "revision": DATASET_REVISION},
        "headline": (f"Cross-validated AUROC (5-fold x 3, 420 patients): imaging + age {cv_auc['Image stack + age']:.2f}, "
                     f"imaging only {cv_auc['Image stack']:.2f}, age only {cv_auc['Age only']:.2f}."),
    }
    write_json(out / "pipeline.json", spec)

    # --- consistency check: the JSON model reproduces sklearn on the test set
    ids = test["patient_id"].tolist()
    for i in range(min(10, len(ids))):
        cls = read_npz(Path(args.features) / manifest.set_index("patient_id").loc[ids[i], "feature_file"])["cls_features"]
        r = score_patient(spec, cls, descriptors.loc[ids[i]].to_dict(), test_age[i])
        assert abs(r["combined_score"] - scores["Imaging + age (final)"][i]) < 1e-6, ids[i]
        assert abs(r["image_score"] - scores["Imaging only (final)"][i]) < 1e-6, ids[i]
    print("pipeline.json reproduces the fitted models.")

    # --- samples for the demo: two mutant and two wildtype test patients
    cohort = pd.read_csv(args.cohort, dtype={"patient_id": str}).set_index("patient_id")
    image_dir = Path(args.image_dir).resolve()
    picks = pd.concat([test[test["label"] == 1].head(2), test[test["label"] == 0].head(2)])
    samples = []
    for row in picks.itertuples():
        files = {m: Path(cohort.loc[row.patient_id, m]).resolve().relative_to(image_dir).as_posix()
                 for m in ("FLAIR", "T1", "T1c", "T2")}
        label = "IDH mutant" if row.label == 1 else "IDH wildtype"
        samples.append({"name": f"{row.patient_id} ({label.split()[1]}, age {row.age:.0f})", "patient_id": row.patient_id,
                        "label": label, "grade": int(row.grade), "age": float(row.age), "files": files})
    write_json(out / "samples.json", samples)
    print(f"Wrote {out}/pipeline.json and {out}/samples.json")


if __name__ == "__main__":
    main()

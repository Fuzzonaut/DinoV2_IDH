"""v3 step C2: recall (both classes) and a paired comparison against the age-only model.

Usage:
    python compare_models.py --results-dir results/v2

Reads run_cv.py's outputs. For every model's selected config:
  * CV  = one score per development patient (mean of its 3 out-of-fold scores), 420 patients / 87 mutants
  * test = the 15-fold ensemble on the 75 test patients / 16 mutants (used once)
Reported: AUROC, recall of IDH-mutant (sensitivity) and of IDH-wildtype (specificity) at the CV-chosen threshold,
mutant recall at a matched 90% wildtype recall (threshold fixed on CV), and a paired bootstrap of the
AUROC difference to "Age only" (same patients resampled for both models).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from idh.cv import mean_oof
from idh.utils import write_json

REFERENCE = "Age only"


def recall(labels, scores, threshold):
    labels, predicted = np.asarray(labels), np.asarray(scores) >= threshold
    tp, fn = int((predicted & (labels == 1)).sum()), int((~predicted & (labels == 1)).sum())
    tn, fp = int((~predicted & (labels == 0)).sum()), int((predicted & (labels == 0)).sum())
    return tp / (tp + fn), tn / (tn + fp), f"{tp}/{tp + fn}", f"{tn}/{tn + fp}"


def threshold_for_specificity(labels, scores, target=0.90):
    """Lowest threshold whose wildtype recall (specificity) on these scores is >= target."""
    negatives = np.sort(np.asarray(scores)[np.asarray(labels) == 0])
    return float(negatives[int(np.ceil(target * len(negatives))) - 1]) + 1e-9


def paired_bootstrap(labels, a, b, repeats=2000, seed=2026):
    """AUROC(a) - AUROC(b) with a 95% interval; patients resampled within each class."""
    labels, a, b = np.asarray(labels), np.asarray(a), np.asarray(b)
    neg, pos = np.flatnonzero(labels == 0), np.flatnonzero(labels == 1)
    rng, diffs = np.random.default_rng(seed), []
    for _ in range(repeats):
        idx = np.concatenate([rng.choice(neg, len(neg)), rng.choice(pos, len(pos))])
        diffs.append(roc_auc_score(labels[idx], a[idx]) - roc_auc_score(labels[idx], b[idx]))
    diffs = np.asarray(diffs)
    return (float(roc_auc_score(labels, a) - roc_auc_score(labels, b)), *np.percentile(diffs, [2.5, 97.5]).tolist(),
            float(np.mean(diffs <= 0)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-dir", default="results/v2")
    p.add_argument("--tag", default="")
    args = p.parse_args()
    out = Path(args.results_dir)
    table = pd.read_csv(out / f"model_comparison{args.tag}.csv")
    oof = pd.read_csv(out / f"oof_predictions{args.tag}.csv", dtype={"patient_id": str})
    test = pd.read_csv(out / f"test_predictions{args.tag}.csv", dtype={"patient_id": str})

    cv_scores = {}
    for r in table.itertuples():
        rows = oof[(oof["model"] == r.model) & (oof["config"] == r.config)]
        if len(rows) == 0 and r.model == "Tumour MIL + descriptors":  # built in run_cv, not stored per config
            continue
        cv_scores[r.model] = mean_oof(rows).set_index("patient_id")
    ref_cv = cv_scores[REFERENCE]

    rows = []
    for r in table.itertuples():
        if r.model not in cv_scores:
            continue
        cv = cv_scores[r.model].loc[ref_cv.index]
        sens, spec, sens_n, spec_n = recall(cv["label"], cv["score"], r.threshold)
        t_sens, t_spec, t_sens_n, t_spec_n = recall(test["label"], test[r.model], r.threshold)
        t90 = threshold_for_specificity(cv["label"], cv["score"], 0.90)
        cv90, _, cv90_n, _ = recall(cv["label"], cv["score"], t90)
        te90, te90_spec, te90_n, _ = recall(test["label"], test[r.model], t90)
        row = {"model": r.model, "cv_auroc": roc_auc_score(cv["label"], cv["score"]),
               "cv_recall_mutant": sens, "cv_recall_mutant_n": sens_n,
               "cv_recall_wildtype": spec, "cv_recall_wildtype_n": spec_n,
               "cv_recall_mutant_at_spec90": cv90, "cv_recall_mutant_at_spec90_n": cv90_n,
               "test_auroc": roc_auc_score(test["label"], test[r.model]),
               "test_recall_mutant": t_sens, "test_recall_mutant_n": t_sens_n,
               "test_recall_wildtype": t_spec, "test_recall_wildtype_n": t_spec_n,
               "test_recall_mutant_at_spec90": te90, "test_recall_mutant_at_spec90_n": te90_n,
               "test_spec_at_spec90_threshold": te90_spec, "threshold": r.threshold}
        if r.model != REFERENCE:
            d, lo, hi, p_cv = paired_bootstrap(cv["label"], cv["score"], ref_cv["score"])
            row.update(cv_auroc_minus_age=d, cv_diff_ci=[lo, hi], cv_p_not_better=p_cv)
            d, lo, hi, p_te = paired_bootstrap(test["label"], test[r.model], test[REFERENCE])
            row.update(test_auroc_minus_age=d, test_diff_ci=[lo, hi], test_p_not_better=p_te)
        rows.append(row)
    result = pd.DataFrame(rows)
    flat = result.drop(columns=[c for c in ("cv_diff_ci", "test_diff_ci") if c in result])
    flat.to_csv(out / f"recall_and_age_comparison{args.tag}.csv", index=False)
    write_json(out / f"recall_and_age_comparison{args.tag}.json", rows)

    pd.set_option("display.width", 250)
    show = result[["model", "cv_auroc", "cv_recall_mutant_n", "cv_recall_wildtype_n", "cv_recall_mutant_at_spec90_n",
                   "test_auroc", "test_recall_mutant_n", "test_recall_wildtype_n", "test_recall_mutant_at_spec90_n"]]
    print(show.round(3).to_string(index=False))
    print("\nAUROC difference to Age only (paired bootstrap, 95% CI; p = share of resamples with no improvement):")
    for row in rows:
        if row["model"] != REFERENCE:
            print(f"  {row['model']:<26} CV {row['cv_auroc_minus_age']:+.3f} [{row['cv_diff_ci'][0]:+.3f}, "
                  f"{row['cv_diff_ci'][1]:+.3f}] p={row['cv_p_not_better']:.3f}   test {row['test_auroc_minus_age']:+.3f} "
                  f"[{row['test_diff_ci'][0]:+.3f}, {row['test_diff_ci'][1]:+.3f}] p={row['test_p_not_better']:.3f}")


if __name__ == "__main__":
    main()

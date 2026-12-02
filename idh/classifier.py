"""The final patient-level classifiers, stored as plain numbers in pipeline.json (no pickles, no PyTorch).

Every model is a standardised logistic regression:   p = sigmoid(intercept + coef . (x - mean) / scale)
* "age"          x = [age]
* "descriptors"  x = the tumour descriptors (named columns)
* "pooled"       x = mean and SD of the tumour slices' DINOv2 CLS vectors (no MIL)
* "image"        x = logit of the image base models          (stack, image only)
* "combined"     x = logit of the image base models + age    (stack with age; the headline model)
"""

import numpy as np


def _logit(p):  # same as idh.cv._logit (kept here so this module needs no PyTorch)
    p = np.clip(np.asarray(p, dtype=float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def linear_to_spec(pipeline, columns=None):
    """sklearn make_pipeline(StandardScaler(), LogisticRegression[CV]) -> dict of plain lists."""
    scaler, logreg = pipeline[0], pipeline[-1]
    spec = {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
            "coef": logreg.coef_[0].tolist(), "intercept": float(logreg.intercept_[0])}
    if columns is not None:
        spec["columns"] = list(columns)
    return spec


def apply_linear(spec, x):
    x = (np.asarray(x, dtype=float) - np.asarray(spec["mean"])) / np.asarray(spec["scale"])
    return float(_sigmoid(spec["intercept"] + x @ np.asarray(spec["coef"])))


def pooled_vector(cls):
    v = np.asarray(cls, dtype=np.float64)
    return np.concatenate([v.mean(axis=0), v.std(axis=0)])


def score_patient(spec, cls, descriptors, age=None):
    """-> {'image_score', 'age_score', 'combined_score', 'base_scores', thresholds, 'predicted_class'}."""
    models = spec["models"]
    base = {}
    for name in spec["image_bases"]:
        m = models[name]
        if name == "descriptors":
            base[name] = apply_linear(m, [descriptors[c] for c in m["columns"]])
        elif name == "pooled":
            base[name] = apply_linear(m, pooled_vector(cls))
        else:
            raise ValueError(f"Unknown base model {name}")
    logits = [_logit(base[n]) for n in spec["image_bases"]]
    out = {"base_scores": base, "image_score": apply_linear(models["image"], logits),
           "image_threshold": spec["thresholds"]["image"]}
    if age is not None and np.isfinite(age):
        out["age_score"] = apply_linear(models["age"], [age])
        out["combined_score"] = apply_linear(models["combined"], logits + [float(age)])
        out["combined_threshold"] = spec["thresholds"]["combined"]
        score, threshold = out["combined_score"], out["combined_threshold"]
    else:
        score, threshold = out["image_score"], out["image_threshold"]
    out["score"], out["threshold"] = score, threshold
    out["predicted_class"] = "IDH mutant" if score >= threshold else "IDH wildtype"
    return out

"""PyTorch-free inference: NIfTI -> tumour mask -> tumour features -> IDH score, on ONNX Runtime.

    from idh.onnx_pipeline import TumourIDHPipeline

    pipe = TumourIDHPipeline("app_model")
    result = pipe.predict({"FLAIR": ..., "T1": ..., "T1c": ..., "T2": ...}, age=45)

Every step reproduces the training code (idh.segmentation, idh.preprocessing, idh.tumour) in numpy;
`tests_onnx_parity.py` checks this against the PyTorch implementation.
Research code, not a medical device.
"""

import json
from pathlib import Path

import numpy as np

from .tumour import load_canonical, tumour_descriptors, tumour_slices

SEG_MODALITIES = ("FLAIR", "T1", "T1c", "T2")
ENCODER_MODALITIES = ("FLAIR", "T1c", "T2")
PRETRAINED_ORDER = [2, 1, 3, 0]  # (FLAIR, T1, T1c, T2) -> segmenter order (T1c, T1, T2, FLAIR)


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_volumes(paths, modalities=SEG_MODALITIES):
    """-> (reference nibabel image, {modality: float32 array}) on one shared RAS grid."""
    arrays, reference = {}, None
    for modality in modalities:
        image, array = load_canonical(paths[modality])
        if array.ndim != 3:
            raise ValueError(f"{modality}: expected a 3-D volume, got shape {array.shape}.")
        if reference is None:
            reference = image
        elif image.shape != reference.shape or not np.allclose(image.affine, reference.affine, atol=1e-3):
            raise ValueError(f"{modality} is not on the same voxel grid as {modalities[0]}. "
                             "The four volumes must be co-registered and skull-stripped.")
        if not np.isfinite(array).all():
            raise ValueError(f"{modality} contains non-finite values.")
        arrays[modality] = array
    return reference, arrays


# --------------------------------------------------------------------------- #
# Segmentation (as idh.segmentation.load_case + predict_pretrained)
# --------------------------------------------------------------------------- #
def segmentation_input(arrays, margin=4):
    brain = np.logical_or.reduce([np.abs(arrays[m]) > 1e-8 for m in SEG_MODALITIES])
    if brain.sum() < 1000:
        raise ValueError("The volumes look empty.")
    nonzero = [np.flatnonzero(brain.any(axis=tuple(j for j in range(3) if j != ax))) for ax in range(3)]
    bbox = [(max(0, int(v[0]) - margin), min(brain.shape[i], int(v[-1]) + 1 + margin)) for i, v in enumerate(nonzero)]
    crop = tuple(slice(a, b) for a, b in bbox)
    channels = []
    for modality in SEG_MODALITIES:
        array = arrays[modality]
        values = array[brain]
        normalized = np.zeros_like(array)
        normalized[brain] = (values - values.mean()) / (values.std() + 1e-6)
        channels.append(normalized[crop])
    image = np.stack(channels).astype(np.float16).astype(np.float32)  # training cached fp16
    return image, bbox


def regions_to_brats(regions):
    tc, wt, et = regions
    out = np.zeros(wt.shape, dtype=np.uint8)
    out[wt | tc | et] = 2
    out[tc | et] = 1
    out[et] = 4
    return out


# --------------------------------------------------------------------------- #
# Encoder input (as idh.preprocessing.prepare_volume + image_batch, torch-free)
# --------------------------------------------------------------------------- #
def normalize_mri(array):
    support = np.abs(array) > 1e-8
    low, high = np.percentile(array[support], [1, 99])
    if high - low < 1e-6:
        raise ValueError("Constant MRI volume.")
    result = np.zeros_like(array, dtype=np.float32)
    result[support] = np.clip((array[support] - low) / (high - low), 0, 1)
    return result, support


def prepare_encoder_volume(reference, arrays, crop_margin=5):
    directions = reference.affine[:3, :3] / np.linalg.norm(reference.affine[:3, :3], axis=0)
    if np.max(np.abs(directions - np.diag(np.diag(directions)))) > 1e-4:
        raise ValueError("Oblique volumes are not supported; resample to an axial grid first.")
    normalized, masks = [], []
    for modality in ENCODER_MODALITIES:
        n, s = normalize_mri(arrays[modality])
        normalized.append(n)
        masks.append(s)
    support = np.logical_or.reduce(masks)
    occupied = [np.flatnonzero(support.any(axis=tuple(j for j in range(3) if j != a))) for a in range(3)]
    starts = [max(0, int(v[0]) - crop_margin) for v in occupied]
    stops = [min(support.shape[i], int(v[-1]) + 1 + crop_margin) for i, v in enumerate(occupied)]
    return {"arrays": normalized, "indices": occupied[2].astype(np.int32), "crop_starts": starts, "crop_stops": stops,
            "voxel_spacing": [float(v) for v in reference.header.get_zooms()[:3]], "resampled_oblique": False,
            "z_mm": occupied[2].astype(np.float64), "fractions": np.zeros(len(occupied[2]), np.float32),
            "area": np.zeros(len(occupied[2]), np.float32)}


def _aa_weights(in_size, out_size):
    """Interpolation matrix (out, in) of torch.nn.functional.interpolate(mode='bilinear', antialias=True,
    align_corners=False) along one axis."""
    scale = in_size / out_size
    support = max(scale, 1.0)
    inv = 1.0 / support
    weights = np.zeros((out_size, in_size), dtype=np.float64)
    for i in range(out_size):
        center = scale * (i + 0.5)
        lo = max(int(center - support + 0.5), 0)
        hi = min(int(center + support + 0.5), in_size)
        j = np.arange(lo, hi)
        w = np.maximum(0.0, 1.0 - np.abs((j - center + 0.5) * inv))
        total = w.sum()
        weights[i, lo:hi] = w / total if total > 0 else 0
    return weights


def letterbox(stack, size, pixel_spacing):
    """(N, C, H, W) -> (N, C, size, size), same maths as idh.preprocessing.letterbox."""
    height, width = stack.shape[-2:]
    physical_h, physical_w = height * pixel_spacing[0], width * pixel_spacing[1]
    scale = size / max(physical_h, physical_w)
    new_h = max(1, min(size, round(physical_h * scale)))
    new_w = max(1, min(size, round(physical_w * scale)))
    wh, ww = _aa_weights(height, new_h), _aa_weights(width, new_w)
    resized = wh @ stack.astype(np.float64) @ ww.T  # (new_h, H) @ (N, C, H, W) @ (W, new_w)
    dh, dw = size - new_h, size - new_w
    out = np.zeros(stack.shape[:2] + (size, size), dtype=np.float32)
    out[..., dh // 2:dh // 2 + new_h, dw // 2:dw // 2 + new_w] = resized
    return out


def image_batch(prepared, positions, image_size=224):
    indices = prepared["indices"][np.asarray(positions, dtype=int)]
    starts, stops = prepared["crop_starts"], prepared["crop_stops"]
    stacked = np.stack([a[starts[0]:stops[0], starts[1]:stops[1], :][:, :, indices].transpose(2, 1, 0)
                        for a in prepared["arrays"]], axis=1)
    zooms = prepared["voxel_spacing"]
    return np.clip(letterbox(stacked, image_size, (zooms[1], zooms[0])), 0, 1)


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
class TumourIDHPipeline:
    def __init__(self, model_dir="app_model", providers=None):
        import onnxruntime as ort

        self.dir = Path(model_dir)
        self.spec = json.loads((self.dir / "pipeline.json").read_text())
        providers = providers or ["CPUExecutionProvider"]
        self.segmenter = ort.InferenceSession(str(self.dir / "segmenter.onnx"), providers=providers)
        self.encoder = ort.InferenceSession(str(self.dir / "encoder.onnx"), providers=providers)
        from .config import TumourConfig
        self.tcfg = TumourConfig(**self.spec["tumour_config"])

    # -- steps -------------------------------------------------------------- #
    def segment(self, reference, arrays):
        image, bbox = segmentation_input(arrays)
        image = image[PRETRAINED_ORDER]
        pad = [(0, 0)] + [(0, (-s) % 8) for s in image.shape[1:]]
        x = np.pad(image, pad)[None].astype(np.float32)
        logits = self.segmenter.run(None, {"image": x})[0][0]
        logits = logits[:, :image.shape[1], :image.shape[2], :image.shape[3]]
        label = regions_to_brats(logits > 0)  # sigmoid(p) > 0.5  <=>  logit > 0
        full = np.zeros(reference.shape, dtype=np.uint8)
        (x0, x1), (y0, y1), (z0, z1) = bbox
        full[x0:x1, y0:y1, z0:z1] = label
        return full

    def encode(self, reference, arrays, mask):
        prepared = prepare_encoder_volume(reference, arrays)
        focused, found = tumour_slices(prepared, mask, self.tcfg)
        cls, patch = [], []
        for start in range(0, len(focused["indices"]), 16):
            positions = np.arange(start, min(start + 16, len(focused["indices"])))
            c, p = self.encoder.run(None, {"images": image_batch(focused, positions)})
            cls.append(c)
            patch.append(p)
        return np.concatenate(cls), np.concatenate(patch), focused, found

    def predict(self, paths, age=None):
        from .classifier import score_patient

        reference, arrays = load_volumes(paths)
        mask = self.segment(reference, arrays)
        if (mask > 0).sum() < 20:
            raise ValueError("No tumour was found by the segmentation model.")
        cls, patch, focused, found = self.encode(reference, arrays, mask)
        descriptors = tumour_descriptors(paths, mask)
        scores = score_patient(self.spec, cls, descriptors, age)
        voxel_ml = float(np.prod(reference.header.get_zooms()[:3])) / 1000
        return {**scores, "mask": mask, "arrays": arrays, "slice_indices": focused["indices"],
                "descriptors": descriptors,
                "volumes_ml": {"whole tumour": float((mask > 0).sum() * voxel_ml),
                               "enhancing": float((mask == 4).sum() * voxel_ml),
                               "necrosis": float((mask == 1).sum() * voxel_ml),
                               "oedema": float((mask == 2).sum() * voxel_ml)}}

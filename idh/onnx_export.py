"""Export the two neural networks of the pipeline to ONNX, so the app runs on onnxruntime (CPU) without PyTorch.

* segmenter.onnx : MONAI BraTS SegResNet. Input (1, 4, X, Y, Z) z-scored, channel order T1c, T1, T2, FLAIR,
                   every spatial size a multiple of 8. Output (1, 3, X, Y, Z) logits TC, WT, ET.
* encoder.onnx   : frozen DINOv2-small with the ImageNet normalisation built in.
                   Input (N, 3, 224, 224) in [0, 1]. Outputs cls (N, 384) and patch_mean (N, 384).
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .features import IMAGENET_MEAN, IMAGENET_STD


class _Encoder(nn.Module):
    def __init__(self, dinov2):
        super().__init__()
        self.dinov2 = dinov2
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, images):
        hidden = self.dinov2(pixel_values=(images - self.mean) / self.std, return_dict=True).last_hidden_state
        return hidden[:, 0], hidden[:, 1:].mean(dim=1)


def export_encoder(frozen, path, opset=17):
    """`frozen`: idh.features.FrozenDINOv2. Checks the ONNX output against PyTorch."""
    model = _Encoder(frozen.encoder).float().cpu().eval()
    example = torch.rand(2, 3, 224, 224)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(model, (example,), str(path), input_names=["images"], output_names=["cls", "patch_mean"],
                          dynamic_axes={"images": {0: "n"}, "cls": {0: "n"}, "patch_mean": {0: "n"}},
                          opset_version=opset, dynamo=False)
        reference = model(example)
    return _check(path, {"images": example.numpy()}, [r.numpy() for r in reference])


def export_segmenter(model, path, opset=17):
    """`model`: MONAI SegResNet (idh.segmentation.load_pretrained)."""
    model = model.float().cpu().eval()
    example = torch.randn(1, 4, 96, 112, 88)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(model, (example,), str(path), input_names=["image"], output_names=["logits"],
                          dynamic_axes={"image": {2: "x", 3: "y", 4: "z"}, "logits": {2: "x", 3: "y", 4: "z"}},
                          opset_version=opset, dynamo=False)
        reference = model(example)
    return _check(path, {"image": example.numpy()}, [reference.numpy()])


def _check(path, inputs, expected):
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    outputs = session.run(None, inputs)
    error = max(float(np.max(np.abs(o - e))) for o, e in zip(outputs, expected))
    if error > 1e-3:
        raise RuntimeError(f"ONNX output differs from PyTorch by {error:.2e}: {path}")
    return error

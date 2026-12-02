"""Gradio web demo: pick a sample patient (or upload four MRI volumes), see the tumour segmentation and the IDH prediction.

Run locally:   python app.py   ->   http://127.0.0.1:7860
Also works as a Hugging Face Space (see README, "Try the model"). Runs on CPU with ONNX Runtime; no PyTorch needed.
"""

import json
import os

import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

from idh.onnx_pipeline import TumourIDHPipeline  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "app_model")
MODALITIES = ("FLAIR", "T1", "T1c", "T2")

pipeline = TumourIDHPipeline(MODEL_DIR)
with open(os.path.join(MODEL_DIR, "samples.json")) as f:
    SAMPLES = {s["name"]: s for s in json.load(f)}
SPEC = pipeline.spec


def fetch_sample(sample):
    """Download the four volumes of a UCSF-PDGM test patient from the Hugging Face mirror (cached)."""
    from huggingface_hub import hf_hub_download

    source = SPEC["sample_source"]
    return {m: hf_hub_download(source["repo"], sample["files"][m], repo_type="dataset", revision=source["revision"])
            for m in MODALITIES}


# ---------------------------------------------------------------------------- #
MASK_CMAP = ListedColormap([(0, 0, 0, 0), (0.95, 0.75, 0.1, 0.55), (0.15, 0.6, 0.95, 0.45), (0.9, 0.15, 0.2, 0.6)])


def plot_case(arrays, mask):
    """Axial, coronal and sagittal views through the tumour's largest axial slice; FLAIR and T1c with the mask."""
    wt = mask > 0
    z = int(np.argmax(wt.sum(axis=(0, 1))))
    x, y = [int(v) for v in np.argwhere(wt[:, :, z]).mean(axis=0)]
    lut = np.zeros(5, dtype=np.uint8)
    lut[[1, 2, 4]] = [1, 2, 3]  # necrosis, oedema, enhancing -> colour index
    cuts = {"axial": (np.s_[:, :, z]), "coronal": (np.s_[:, y, :]), "sagittal": (np.s_[x, :, :])}

    fig, axes = plt.subplots(2, 3, figsize=(11, 7.4))
    for row, modality in enumerate(("FLAIR", "T1c")):
        volume = arrays[modality]
        high = np.percentile(volume[volume > 0], 99.5)
        for col, (name, cut) in enumerate(cuts.items()):
            ax = axes[row, col]
            ax.imshow(np.rot90(volume[cut]), cmap="gray", vmin=0, vmax=high)
            if row == 0:
                ax.imshow(np.rot90(lut[mask[cut]]), cmap=MASK_CMAP, vmin=0, vmax=3, interpolation="nearest")
                ax.set_title(name, fontsize=10)
            ax.set_xticks([])
            ax.set_yticks([])
        axes[row, 0].set_ylabel(modality + (" + mask" if row == 0 else ""), fontsize=10)
    handles = [plt.Rectangle((0, 0), 1, 1, color=MASK_CMAP(i)) for i in (1, 2, 3)]
    fig.legend(handles, ["necrotic / non-enhancing core", "oedema", "enhancing tumour"], loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig


def analyze(sample_name, flair, t1, t1c, t2, age):
    uploads = {"FLAIR": flair, "T1": t1, "T1c": t1c, "T2": t2}
    truth = ""
    if any(uploads.values()):
        if not all(uploads.values()):
            raise gr.Error("Upload all four volumes (FLAIR, T1, T1c, T2) or none of them.")
        paths = {m: (v if isinstance(v, str) else v.name) for m, v in uploads.items()}
    elif sample_name:
        sample = SAMPLES[sample_name]
        paths = fetch_sample(sample)
        truth = f"**Pathology label for this patient:** {sample['label']} (grade {sample['grade']})"
    else:
        raise gr.Error("Pick a sample or upload four MRI volumes.")
    age = None if age in (None, "") else float(age)

    try:
        r = pipeline.predict(paths, age=age)
    except ValueError as error:
        raise gr.Error(str(error))

    lines = [f"### Prediction: **{r['predicted_class']}**",
             f"Score {r['score']:.2f} (threshold {r['threshold']:.2f}, chosen on cross-validation)."]
    if age is None:
        lines.append("_No age given: the image-only model is used._")
    lines.append("")
    lines.append("| model | IDH-mutant score |\n|---|---|")
    if age is not None:
        lines.append(f"| **imaging + age** (headline) | **{r['combined_score']:.2f}** |")
    lines.append(f"| imaging only | {r['image_score']:.2f} |")
    if age is not None:
        lines.append(f"| age only (reference) | {r['age_score']:.2f} |")
    v = r["volumes_ml"]
    lines.append("")
    lines.append(f"**Tumour (automatic segmentation):** {v['whole tumour']:.1f} ml in total; "
                 f"enhancing {v['enhancing']:.1f} ml, necrotic/non-enhancing core {v['necrosis']:.1f} ml, oedema {v['oedema']:.1f} ml; "
                 f"{len(r['slice_indices'])} tumour slices encoded.")
    if truth:
        lines.append("\n" + truth)
    label = {"IDH mutant": r["score"], "IDH wildtype": 1 - r["score"]}
    return plot_case(r["arrays"], r["mask"]), label, "\n".join(lines)


def fill_from_sample(sample_name):
    s = SAMPLES.get(sample_name)
    return gr.update(value=s["age"]) if s else gr.update()


# ---------------------------------------------------------------------------- #
with gr.Blocks(title="Glioma IDH predictor") as demo:
    gr.Markdown(
        "# Glioma IDH-mutation demo\n"
        "Segments the tumour with a pretrained BraTS model, encodes only the tumour region "
        "(frozen DINOv2 + hand-crafted tumour descriptors) and predicts **IDH mutant vs. wildtype**. "
        f"Trained on [UCSF-PDGM](https://www.cancerimagingarchive.net/collection/ucsf-pdgm/). {SPEC['headline']}\n\n"
        "Input: four co-registered, skull-stripped 1 mm volumes (NIfTI), as in UCSF-PDGM / BraTS.\n\n"
        "⚠️ **Portfolio project, not a medical device.** Do not use it for any clinical decision."
    )
    with gr.Row():
        with gr.Column(scale=1):
            sample = gr.Dropdown(list(SAMPLES), value=list(SAMPLES)[0],
                                 label="Try a held-out test patient (downloaded from Hugging Face, ~25 MB)")
            gr.Markdown("…or upload your own four volumes:")
            with gr.Row():
                flair = gr.File(label="FLAIR", file_types=[".nii", ".gz"])
                t1 = gr.File(label="T1", file_types=[".nii", ".gz"])
            with gr.Row():
                t1c = gr.File(label="T1 + contrast", file_types=[".nii", ".gz"])
                t2 = gr.File(label="T2", file_types=[".nii", ".gz"])
            age = gr.Number(label="Age at MRI (optional, improves the prediction)")
            button = gr.Button("Analyze", variant="primary")
        with gr.Column(scale=2):
            plot = gr.Plot(label="Tumour segmentation")
            label = gr.Label(num_top_classes=2, label="Prediction")
            summary = gr.Markdown()

    sample.change(fill_from_sample, sample, age)
    button.click(analyze, [sample, flair, t1, t1c, t2, age], [plot, label, summary])
    demo.load(fill_from_sample, sample, age)


if __name__ == "__main__":
    demo.launch()

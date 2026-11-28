"""
Figures with English labels for the Final paper-style report (all generated from saved predictions/tables).

    python make_paper_figures.py --iid results --ood results_ood --final results_final --data-root /content/data --out paper_figures
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from src.confusion import per_seed_cms
from src.data import CLASS_NAMES

ORDER = ["simple_cnn", "mobilenetv3_small", "resnet18", "convnext_tiny"]
PRETTY = {"simple_cnn": "Simple CNN", "mobilenetv3_small": "MobileNetV3-S", "resnet18": "ResNet-18",
          "convnext_tiny": "ConvNeXt-T"}
LABEL = {"healthy": "healthy", "black_rot": "Black rot", "esca": "esca", "leaf_blight": "leaf blight"}
LIGHT, DARK = "#A4C3A2", "#3F6640"
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "font.family": "serif"})


def load(res):
    met, preds = [], {}
    for d in sorted(glob.glob(os.path.join(res, "runs", "*"))):
        f = os.path.join(d, "metrics.json")
        if os.path.exists(f):
            m = json.load(open(f))
            met.append(m)
            preds[(m["model"], m["seed"])] = pd.read_csv(os.path.join(d, "predictions.csv"))
    return pd.DataFrame(met), preds


def save(fig, out, name):
    fig.savefig(os.path.join(out, name), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iid", default="results")
    ap.add_argument("--ood", default="results_ood")
    ap.add_argument("--final", default="results_final")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", default="paper_figures")
    ap.add_argument("--gradcam", default=None, help="gradcam.png written by make_report.py (default: <iid>/figures)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    mi, pi = load(a.iid)
    mo, po = load(a.ood)
    prof = pd.read_csv(os.path.join(a.iid, "profile.csv")).set_index("model")

    # Fig: macro-F1 IID vs OOD
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    x = np.arange(len(ORDER))
    for k, (res, lab, col) in enumerate([(mi, "IID (random split)", LIGHT), (mo, "OOD (unseen vineyards)", DARK)]):
        g = [res[res.model == m].macro_f1 for m in ORDER]
        b = ax.bar(x + (k - 0.5) * 0.38, [s.mean() for s in g], 0.38, yerr=[s.std(ddof=1) for s in g],
                   capsize=2, label=lab, color=col, error_kw={"lw": 0.8})
    ax.set_xticks(x, ["Simple\nCNN", "MobileNet\nV3-S", "ResNet\n-18", "ConvNeXt\n-T"], fontsize=8)
    ax.set_ylim(0.80, 1.03)
    ax.set_ylabel("Test macro-F1")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, a.out, "fig_rq1_iid_vs_ood.pdf")

    # Fig: per-class delta F1
    rows = []
    for res, split in [(mi, "IID"), (mo, "OOD")]:
        for _, r in res.iterrows():
            for c in CLASS_NAMES:
                rows.append({"model": r.model, "split": split, "cls": c, "f1": r.per_class[c]["f1"]})
    pc = pd.DataFrame(rows).groupby(["model", "cls", "split"]).f1.mean().unstack()
    pc["delta"] = pc.IID - pc.OOD
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    cls_order = ["healthy", "esca", "leaf_blight", "black_rot"]
    shades = ["#dfe7de", "#bcd3ba", "#86a985", DARK]
    w = 0.2
    for k, m in enumerate(ORDER):
        ax.bar(np.arange(4) + (k - 1.5) * w, [pc.loc[(m, c), "delta"] for c in cls_order], w,
               color=shades[k], label=PRETTY[m])
    ax.axhline(0, color="#333", lw=0.6)
    ax.set_xticks(range(4), [LABEL[c] for c in cls_order])
    ax.set_ylabel("ΔF1 = F1$_{IID}$ − F1$_{OOD}$")
    ax.legend(frameon=False, fontsize=7, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=1, columnspacing=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, a.out, "fig_perclass_delta.pdf")

    # Fig: confusion matrices of ConvNeXt-T, IID vs OOD, mean ± std per seed
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3))
    for ax, (res, preds, name) in zip(axes, [(mi, pi, "IID"), (mo, po, "OOD (unseen vineyards)")]):
        cms = per_seed_cms(preds, "convnext_tiny", sorted(res[res.model == "convnext_tiny"].seed))
        mean, std = cms.mean(0), cms.std(0, ddof=1)
        pct = (cms / cms.sum(2, keepdims=True).clip(min=1)).mean(0)
        ax.imshow(pct, cmap="Greens", vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{mean[i, j]:.1f}±{std[i, j]:.1f}\n{pct[i, j]:.0%}", ha="center", va="center",
                        fontsize=7, color="white" if pct[i, j] > 0.5 else "black")
        ax.set_xticks(range(4), [LABEL[c] for c in CLASS_NAMES], rotation=25, ha="right")
        ax.set_yticks(range(4), [LABEL[c] for c in CLASS_NAMES])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"ConvNeXt-T, {name}")
    fig.subplots_adjust(left=0.12, right=0.99, bottom=0.22, top=0.92, wspace=0.55)
    save(fig, a.out, "fig_confusion_convnext.pdf")

    # Fig: macro-F1 vs GFLOPs (IID and OOD)
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    for m in ORDER:
        fl = prof.loc[m, "flops"] / 1e9
        fi, fo = mi[mi.model == m].macro_f1.mean(), mo[mo.model == m].macro_f1.mean()
        ax.plot([fl, fl], [fi, fo], color="#999", lw=0.8, zorder=1)
        ax.scatter(fl, fi, s=22, color=LIGHT, edgecolor=DARK, lw=0.6, zorder=2, label="IID" if m == ORDER[0] else None)
        ax.scatter(fl, fo, s=22, color=DARK, zorder=3, label="OOD" if m == ORDER[0] else None)
        right = m == "convnext_tiny"
        ax.annotate(PRETTY[m], (fl, max(fi, fo)), textcoords="offset points", xytext=(-4, 5) if right else (4, 5),
                    ha="right" if right else "left", fontsize=7)
    ax.set_xscale("log")
    ax.set_xlim(0.06, 18)
    ax.set_xlabel("GFLOPs per 224×224 image (log)")
    ax.set_ylabel("Test macro-F1")
    ax.legend(frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, a.out, "fig_f1_vs_flops.pdf")

    # Fig: OOD error gallery (top 12 by number of models wrong)
    audit = pd.read_csv(os.path.join(a.final, "tables", "ood_error_audit.csv"), encoding="utf-8-sig").head(12)
    ABBR = {"healthy": "H", "black_rot": "BR", "esca": "E", "leaf_blight": "LB"}
    fig, axes = plt.subplots(2, 6, figsize=(7.0, 3.1))
    for ax, (i, r) in zip(axes.ravel(), audit.iterrows()):
        ax.imshow(Image.open(os.path.join(a.data_root, r.sample_id)).convert("RGB").resize((224, 224)))
        ax.set_title(f"#{i + 1}  {ABBR[r.true_label]} → {ABBR[r.du_doan]}  ({r.so_mo_hinh_sai}/4)", fontsize=7)
        ax.axis("off")
    plt.tight_layout(pad=0.4, w_pad=0.3, h_pad=0.6)
    save(fig, a.out, "fig_ood_errors.pdf")
    gc = os.path.join(a.iid, "figures", "gradcam.png")
    if a.gradcam:
        gc = a.gradcam
    if os.path.exists(gc):
        gradcam_english(gc, pi, a.data_root, a.out)
    print("Saved figures to", a.out)


def gradcam_english(src, preds, data_root, out):
    """Re-title the Grad-CAM panel written by make_report.py (needs the checkpoint, so it is made on Colab)
    with English labels. The 12 images and their labels are re-derived from the ResNet-18 seed-42 predictions
    with the same selection rule as make_report.py; the predicted label of that checkpoint equals pred_label."""
    from PIL import ImageDraw, ImageFont
    # Panel order and labels as printed on the Colab figure (annotations/gradcam_panel_labels.csv). The
    # predicted label is the one Grad-CAM computed on the full-resolution image, which can differ from
    # pred_label in predictions.csv (computed on the 256-px cache); this happens for the last panel.
    lab = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "annotations",
                                   "gradcam_panel_labels.csv")).set_index("sample_id")
    pick = list(lab.index)
    im = Image.open(src).convert("RGB")
    a = np.asarray(im).astype(int)
    nonwhite = a.sum(2) < 720

    def runs(v, th):
        r, s = [], None
        for i, x in enumerate(v > th):
            if x and s is None:
                s = i
            if not x and s is not None:
                r.append((s, i)); s = None
        if s is not None:
            r.append((s, len(v)))
        return r
    cols = [c for c in runs(nonwhite.sum(0), 300) if c[1] - c[0] > 100][:6]
    tiles = [r for r in runs(nonwhite.sum(1), 1000) if r[1] - r[0] > 100]
    d = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 15)
    except OSError:
        font = ImageFont.load_default()
    for row, (y0, _) in enumerate(tiles):
        for col, (x0, x1) in enumerate(cols):
            k = row * 6 + col
            if k >= len(pick):
                continue
            t, p = lab.loc[pick[k], "true_label"], lab.loc[pick[k], "gradcam_pred"]
            d.rectangle([x0 - 8, y0 - 44, x1 + 8, y0 - 2], fill="white")
            color = (200, 0, 0) if t != p else (0, 0, 0)
            for j, txt in enumerate([f"true: {LABEL[t]}", f"pred: {LABEL[p]}"]):
                w = d.textlength(txt, font=font)
                d.text(((x0 + x1) / 2 - w / 2, y0 - 42 + j * 19), txt, fill=color, font=font)
    # drop the Vietnamese suptitle band and the empty gap between the two rows
    top = tiles[0][0] - 48
    parts = [im.crop((0, max(top, 0), im.width, tiles[0][1] + 4)),
             im.crop((0, tiles[1][0] - 48, im.width, tiles[1][1] + 4))] if len(tiles) > 1 else [im]
    outim = Image.new("RGB", (im.width, sum(p.height for p in parts)), "white")
    y = 0
    for part in parts:
        outim.paste(part, (0, y)); y += part.height
    outim.save(os.path.join(out, "fig_gradcam_resnet18.jpg"), quality=90)


if __name__ == "__main__":
    main()

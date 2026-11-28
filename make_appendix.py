"""
Extra analyses for the Final report (appendix). Uses saved predictions, the split files and the images;
no training and no GPU needed.

    python make_appendix.py --iid results --ood results_ood --final results_final \
        --data-root /content/data --metadata /content/metadata.json --out appendix

Outputs (in --out):
  tab_ood_vineyards.csv        images per class for every val/test vineyard of the OOD split
  tab_ood_vineyards_all.csv    images per class for all 28 vineyards (domains) and their split
  tab_ood_vineyards_all.csv    images per class for all 28 vineyards (train, val and test domains)
  tab_bootstrap_ci.csv         95% bootstrap CI (test images resampled) for macro-F1, Black rot F1, delta F1
  tab_metadata_predictability.csv  can color features predict vineyard / lighting / weather? (5-fold CV vs chance)
  tab_metadata_consistency.csv     do identical images carry the same metadata value?
  tab_metadata_chi2_clean.csv      chi-square test of class vs vineyard / lighting / weather on the clean set
  tab_error_composition.csv        all misclassifications of the 12 runs per protocol, by type
  tab_brightness_per_class.csv     mean grey-level brightness of the clean images per class
  fig_confusion_all.pdf        confusion matrices (mean +- std over seeds) of all 4 models, IID and OOD
  fig_ood_audit_all.pdf        all manually audited OOD errors with their main cause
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.confusion import per_seed_cms
from src.data import CLASS_NAMES
from src.metadata_shortcut import color_features

ORDER = ["simple_cnn", "mobilenetv3_small", "resnet18", "convnext_tiny"]
PRETTY = {"simple_cnn": "Simple CNN", "mobilenetv3_small": "MobileNetV3-S", "resnet18": "ResNet-18",
          "convnext_tiny": "ConvNeXt-T"}
LABEL = {"healthy": "healthy", "black_rot": "Black rot", "esca": "esca", "leaf_blight": "leaf blight"}
FOLDER = {"healthy": "healthy", "Black rot": "black_rot", "esca": "esca", "leaf blight": "leaf_blight"}
META = {"vineyard": "Location.Vineyard", "lighting": "Environmental_Conditions.Lighting",
        "weather": "Environmental_Conditions.Weather", "time": "Environmental_Conditions.Time_of_Capture"}
plt.rcParams.update({"font.size": 8, "font.family": "serif"})


def load_preds(res):
    preds = {}
    for f in sorted(glob.glob(os.path.join(res, "runs", "*", "metrics.json"))):
        m = json.load(open(f))
        preds[(m["model"], m["seed"])] = pd.read_csv(os.path.join(os.path.dirname(f), "predictions.csv"))
    return preds


def vineyard_table(split_csv, out):
    s = pd.read_csv(split_csv)
    s = s[s.split.isin(["val", "test"])]
    t = pd.crosstab([s.split, s.vineyard], s.cls)[["healthy", "esca", "leaf blight", "Black rot"]]
    t["total"] = t.sum(axis=1)
    t = t.reset_index()
    t["vineyard"] = t.vineyard.str.replace("Vineyard_", "V")
    t = t.sort_values(["split", "vineyard"], key=lambda c: c.map({"test": 1, "val": 0}) if c.name == "split"
                      else c.str[1:].astype(int))
    t.to_csv(os.path.join(out, "tab_ood_vineyards.csv"), index=False)
    print(t.to_string(index=False))
    # every domain (all 28 vineyards, including the 20 training vineyards)
    s = pd.read_csv(split_csv)
    a = pd.crosstab([s.split, s.vineyard], s.cls)[["healthy", "esca", "leaf blight", "Black rot"]]
    a["total"] = a.sum(axis=1)
    a = a.reset_index()
    a["vineyard"] = a.vineyard.str.replace("Vineyard_", "V")
    a["order"] = a.split.map({"train": 0, "val": 1, "test": 2})
    a = a.sort_values(["order", "vineyard"], key=lambda c: c if c.name == "order" else c.str[1:].astype(int)).drop(columns="order")
    a.to_csv(os.path.join(out, "tab_ood_vineyards_all.csv"), index=False)
    print(a.to_string(index=False))
    # all 28 vineyards (train, validation and test domains)
    full = pd.read_csv(split_csv)
    f = pd.crosstab([full.split, full.vineyard], full.cls)[["healthy", "esca", "leaf blight", "Black rot"]]
    f["total"] = f.sum(axis=1)
    f = f.reset_index()
    f["vineyard"] = f.vineyard.str.replace("Vineyard_", "V")
    f["_s"] = f.split.map({"train": 0, "val": 1, "test": 2})
    f["_v"] = f.vineyard.str[1:].astype(int)
    f = f.sort_values(["_s", "_v"]).drop(columns=["_s", "_v"])
    f.to_csv(os.path.join(out, "tab_ood_vineyards_all.csv"), index=False)
    print(f.to_string(index=False))


def bootstrap(pi, po, out, B=2000, seed=0):
    """Resample test images with replacement; the statistic is the mean over the 3 seeds."""
    rng = np.random.default_rng(seed)
    rows = []

    def stats(preds, model):
        runs = [preds[k] for k in sorted(preds) if k[0] == model]
        y = runs[0].true_label.values
        assert all((r.true_label.values == y).all() for r in runs)
        P = [r.pred_label.values for r in runs]
        n = len(y)
        idx = rng.integers(0, n, size=(B, n))
        mf = np.empty(B)
        br = np.empty(B)
        for b in range(B):
            yy = y[idx[b]]
            mf[b] = np.mean([f1_score(yy, p[idx[b]], labels=CLASS_NAMES, average="macro", zero_division=0) for p in P])
            br[b] = np.mean([f1_score(yy, p[idx[b]], labels=["black_rot"], average="macro", zero_division=0)
                             for p in P])
        point = np.mean([f1_score(y, p, labels=CLASS_NAMES, average="macro") for p in P])
        point_br = np.mean([f1_score(y, p, labels=["black_rot"], average="macro") for p in P])
        return point, mf, point_br, br

    for m in ORDER:
        fi, bi, bri, bbi = stats(pi, m)
        fo, bo, bro, bbo = stats(po, m)
        d = bi - bo
        rows.append({"model": PRETTY[m],
                     "IID macro-F1": fi, "IID 95% CI": f"[{np.percentile(bi, 2.5):.3f}, {np.percentile(bi, 97.5):.3f}]",
                     "OOD macro-F1": fo, "OOD 95% CI": f"[{np.percentile(bo, 2.5):.3f}, {np.percentile(bo, 97.5):.3f}]",
                     "delta F1": fi - fo, "delta 95% CI": f"[{np.percentile(d, 2.5):.3f}, {np.percentile(d, 97.5):.3f}]",
                     "P(delta>0)": (d > 0).mean(),
                     "IID BR F1": bri, "IID BR CI": f"[{np.percentile(bbi, 2.5):.3f}, {np.percentile(bbi, 97.5):.3f}]",
                     "OOD BR F1": bro, "OOD BR CI": f"[{np.percentile(bbo, 2.5):.3f}, {np.percentile(bbo, 97.5):.3f}]"})
    t = pd.DataFrame(rows).round(3)
    t.to_csv(os.path.join(out, "tab_bootstrap_ci.csv"), index=False)
    print(t.to_string(index=False))


def confusion_all(pi, po, out):
    fig, axes = plt.subplots(4, 2, figsize=(6.6, 12.4))
    for r, m in enumerate(ORDER):
        for c, (preds, name) in enumerate([(pi, "IID"), (po, "OOD")]):
            ax = axes[r, c]
            cms = per_seed_cms(preds, m, sorted(k[1] for k in preds if k[0] == m))
            mean, std = cms.mean(0), cms.std(0, ddof=1)
            pct = (cms / cms.sum(2, keepdims=True).clip(min=1)).mean(0)
            ax.imshow(pct, cmap="Greens", vmin=0, vmax=1)
            for i in range(4):
                for j in range(4):
                    ax.text(j, i, f"{mean[i, j]:.1f}±{std[i, j]:.1f}\n{pct[i, j]:.0%}", ha="center", va="center",
                            fontsize=6.5, color="white" if pct[i, j] > 0.5 else "black")
            ax.set_xticks(range(4), [LABEL[k] for k in CLASS_NAMES], rotation=30, ha="right")
            ax.set_yticks(range(4), [LABEL[k] for k in CLASS_NAMES])
            ax.set_title(f"{PRETTY[m]}, {name}")
            if r == 3:
                ax.set_xlabel("Predicted")
            if c == 0:
                ax.set_ylabel("True")
    fig.tight_layout(w_pad=2.0, h_pad=1.2)
    fig.savefig(os.path.join(out, "fig_confusion_all.pdf"), bbox_inches="tight")
    plt.close(fig)


CAUSE_EN = {"Black rot ↔ leaf blight": "similar spots",
            "healthy → esca": "dry leaves/red stems",
            "esca → healthy": "tiny/blurry symptoms",
            "kiểu chụp": "capture style"}


def cause_en(text):
    for k, v in CAUSE_EN.items():
        if k in str(text):
            return v
    return "capture style"


def audit_gallery(final, root, out):
    a = pd.read_csv(os.path.join(final, "tables", "ood_error_audit.csv"), encoding="utf-8-sig")
    a = a[a.nguyen_nhan_chinh.notna()].reset_index(drop=True)
    ab = {"healthy": "H", "black_rot": "BR", "esca": "E", "leaf_blight": "LB"}
    n = len(a)
    cols = 6
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(7.0, 1.55 * rows))
    for ax in axes.ravel():
        ax.axis("off")
    for (i, r), ax in zip(a.iterrows(), axes.ravel()):
        ax.imshow(Image.open(os.path.join(root, r.sample_id)).convert("RGB").resize((200, 200)))
        ax.set_title(f"#{i + 1} {ab[r.true_label]}→{ab[r.du_doan]} ({r.so_mo_hinh_sai}/4)\n{cause_en(r.nguyen_nhan_chinh)}",
                     fontsize=5.6)
    fig.tight_layout(pad=0.3, w_pad=0.2, h_pad=0.5)
    fig.savefig(os.path.join(out, "fig_ood_audit_all.jpg"), dpi=220, bbox_inches="tight")
    plt.close(fig)
    a.assign(cause_en=a.nguyen_nhan_chinh.map(cause_en)).to_csv(os.path.join(out, "tab_ood_audit_all.csv"),
                                                                 index=False, encoding="utf-8-sig")
    print("audit images:", n, a.nguyen_nhan_chinh.map(cause_en).value_counts().to_dict())


def error_composition(pi, po, out):
    """Black rot <-> leaf blight, esca <-> healthy, or across capture styles (close-up vs canopy classes)."""
    rows = []
    for name, preds in [("IID", pi), ("OOD", po)]:
        e = pd.concat(preds.values())
        e = e[e.true_label != e.pred_label]
        pair = e.apply(lambda r: frozenset([r.true_label, r.pred_label]), axis=1)
        kind = pair.map(lambda s: "Black rot <-> leaf blight" if s == {"black_rot", "leaf_blight"}
                        else "esca <-> healthy" if s == {"esca", "healthy"} else "across capture styles")
        for k, n in kind.value_counts().items():
            rows.append({"protocol": name, "error type": k, "errors": n, "share": round(n / len(e), 3),
                         "total errors (12 runs)": len(e)})
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(out, "tab_error_composition.csv"), index=False)
    print(t.to_string(index=False))


def brightness(split_csv, root, out):
    s = pd.read_csv(split_csv)
    b = [np.asarray(Image.open(os.path.join(root, p)).convert("L").resize((128, 128))).mean() / 255 for p in s.relpath]
    t = s.assign(brightness=b).groupby("cls").brightness.agg(["mean", "std", "count"]).round(3).reset_index()
    t.to_csv(os.path.join(out, "tab_brightness_per_class.csv"), index=False)
    print(t.to_string(index=False))


def metadata_checks(split_csv, root, meta_path, groups_csv, out):
    md = pd.json_normalize(json.load(open(meta_path, encoding="utf-8"))).set_index("image_filename")
    # 1) consistency across identical copies (all files, before cleaning)
    if groups_csv and os.path.exists(groups_csv):
        g = pd.read_csv(groups_csv)
        g = g.join(md, on="file")
        multi = g[g.groupby("group").file.transform("size") > 1]
        n = multi.group.nunique()
        rows = [{"field": k, "groups with copies": n,
                 "groups whose copies disagree": int((multi.groupby("group")[v].nunique() > 1).sum())}
                for k, v in META.items()]
        t = pd.DataFrame(rows)
        t["share"] = (t["groups whose copies disagree"] / n).round(3)
        t.to_csv(os.path.join(out, "tab_metadata_consistency.csv"), index=False)
        print(t.to_string(index=False))
    # 2) can image color predict the metadata value? (clean images, 5-fold stratified CV)
    s = pd.read_csv(split_csv)
    s["file"] = s.relpath.str.split("/").str[-1]
    s = s.join(md, on="file")
    from scipy.stats import chi2_contingency
    chi = [{"field": k, "chi2 p-value (class vs field, clean set)": round(chi2_contingency(pd.crosstab(s[META[k]], s.cls))[1], 3)}
           for k in ["vineyard", "lighting", "weather"]]
    pd.DataFrame(chi).to_csv(os.path.join(out, "tab_metadata_chi2_clean.csv"), index=False)
    print(pd.DataFrame(chi).to_string(index=False))
    X = np.stack([color_features(os.path.join(root, p)) for p in s.relpath])
    rows = []
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
    rng = np.random.default_rng(42)
    targets = {"class (reference)": s.cls, "vineyard": s[META["vineyard"]], "lighting": s[META["lighting"]],
               "weather": s[META["weather"]]}
    for name, y in targets.items():
        y = y.values
        acc = cross_val_score(model, X, y, cv=cv, scoring="accuracy").mean()
        perm = [cross_val_score(model, X, rng.permutation(y), cv=cv, scoring="accuracy").mean() for _ in range(10)]
        rows.append({"target": name, "classes": len(set(y)),
                     "majority baseline": pd.Series(y).value_counts(normalize=True).iloc[0],
                     "color-feature accuracy (5-fold)": acc,
                     "shuffled-label accuracy (mean of 10)": np.mean(perm),
                     "shuffled max": np.max(perm)})
    t = pd.DataFrame(rows).round(3)
    t.to_csv(os.path.join(out, "tab_metadata_predictability.csv"), index=False)
    print(t.to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iid", default="results")
    ap.add_argument("--ood", default="results_ood")
    ap.add_argument("--final", default="results_final")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--metadata", required=True)
    ap.add_argument("--groups", default=None, help="meta_groups.csv from src/prepare_split.py (optional)")
    ap.add_argument("--ood-split", default="splits/split_ood_vineyard.csv")
    ap.add_argument("--iid-split", default="splits/split_gvlid_clean.csv")
    ap.add_argument("--out", default="appendix")
    ap.add_argument("--skip-color", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pi, po = load_preds(a.iid), load_preds(a.ood)
    vineyard_table(a.ood_split, a.out)
    bootstrap(pi, po, a.out)
    confusion_all(pi, po, a.out)
    audit_gallery(a.final, a.data_root, a.out)
    error_composition(pi, po, a.out)
    if not a.skip_color:
        brightness(a.iid_split, a.data_root, a.out)
        metadata_checks(a.iid_split, a.data_root, a.metadata, a.groups, a.out)
    print("Saved to", a.out)


if __name__ == "__main__":
    main()

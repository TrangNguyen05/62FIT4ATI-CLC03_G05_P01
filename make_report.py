"""
Tạo bảng và hình cho Midterm từ thư mục kết quả của run_experiments.py (mọi số liệu sinh từ code).

    python make_report.py --results results --data-root /content/data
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
import torch
import yaml
from PIL import Image
from src.confusion import confused_pairs, merge_manual_audit, per_seed_cms, plot_cm
from src.data import CLASS_NAMES, IMAGENET_MEAN, IMAGENET_STD, load_split
from src.gradcam import GradCAM, overlay
from src.models import build_model, gradcam_layer

ORDER = ["simple_cnn", "mobilenetv3_small", "resnet18", "convnext_tiny"]
PRETTY = {"simple_cnn": "Simple CNN", "mobilenetv3_small": "MobileNetV3-Small", "resnet18": "ResNet-18",
          "convnext_tiny": "ConvNeXt-Tiny", "deit_tiny": "DeiT-Tiny", "color_hist_logreg": "Histogram màu + LogReg"}


def load_runs(res):
    metrics, preds = [], {}
    for d in sorted(glob.glob(os.path.join(res, "runs", "*"))):
        m = os.path.join(d, "metrics.json")
        if os.path.exists(m):
            js = json.load(open(m))
            metrics.append(js)
            preds[(js["model"], js["seed"])] = pd.read_csv(os.path.join(d, "predictions.csv"))
    return pd.DataFrame(metrics), preds


def ms(s):
    return f"{s.mean():.3f} ± {s.std(ddof=1):.3f}" if len(s) > 1 else f"{s.mean():.3f}"


def color_baseline(cfg, data_root):
    """Mốc tham chiếu: histogram màu HSV + hồi quy logistic (xem src/metadata_shortcut.py)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from src.metadata_shortcut import color_features
    df = load_split(cfg["split_csv"])
    X = np.stack([color_features(os.path.join(data_root, p)) for p in df.relpath])
    tr, te = (df.split == "train").values, (df.split == "test").values
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))
    clf.fit(X[tr], df.label[tr])
    pred = clf.predict(X[te])
    return {"accuracy": accuracy_score(df.label[te], pred), "macro_f1": f1_score(df.label[te], pred, average="macro")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--split-csv", default=None)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    if args.split_csv:
        cfg["split_csv"] = args.split_csv
    R = args.results
    T, F = os.path.join(R, "tables"), os.path.join(R, "figures")
    os.makedirs(T, exist_ok=True)
    os.makedirs(F, exist_ok=True)

    met, preds = load_runs(R)
    prof = pd.read_csv(os.path.join(R, "profile.csv"))
    models = [m for m in ORDER if m in set(met.model)] + sorted(set(met.model) - set(ORDER))

    # ---- Bảng 1: kết quả chính (trung bình ± độ lệch chuẩn qua các seed) ----
    rows = []
    for m in models:
        g, p = met[met.model == m], prof[prof.model == m].iloc[0]
        rows.append({"Mô hình": PRETTY.get(m, m), "Checkpoint": p.timm_id if isinstance(p.timm_id, str) else "train từ đầu",
                     "Số seed": len(g), "Accuracy": ms(g.accuracy), "Macro-F1": ms(g.macro_f1),
                     "Tham số (M)": round(p.params / 1e6, 2), "GFLOPs": round(p.flops / 1e9, 2),
                     "GMACs": round(p.flops / 2e9, 2), f"Độ trễ ms/ảnh ({p.latency_device})": round(p.latency_ms, 2),
                     "Thời gian train (s)": round(g.train_time_s.mean(), 1), "Epoch tốt nhất": ms(g.best_epoch),
                     "_f1": g.macro_f1.mean(), "_flops": p.flops / 1e9, "_model": m})
    cb = color_baseline(cfg, args.data_root)
    rows.append({"Mô hình": PRETTY["color_hist_logreg"], "Checkpoint": "không có (mốc tham chiếu)", "Số seed": 1,
                 "Accuracy": f"{cb['accuracy']:.3f}", "Macro-F1": f"{cb['macro_f1']:.3f}"})
    main_tab = pd.DataFrame(rows)
    show = main_tab.drop(columns=[c for c in main_tab if c.startswith("_")])
    show = show.astype(object).where(show.notna(), "–")   # ô không áp dụng (mốc màu) ghi "–" thay vì nan
    show.to_csv(os.path.join(T, "table_main_results.csv"), index=False, encoding="utf-8-sig")

    # ---- Bảng 2: precision / recall / F1 từng lớp (trung bình qua seed) ----
    pc = []
    for m in models:
        for c in CLASS_NAMES:
            vals = pd.DataFrame([r["per_class"][c] for _, r in met[met.model == m].iterrows()])
            pc.append({"Mô hình": PRETTY.get(m, m), "Lớp": c, "Precision": round(vals.precision.mean(), 3),
                       "Recall": round(vals.recall.mean(), 3), "F1": round(vals.f1.mean(), 3),
                       "F1 std": round(vals.f1.std(ddof=1), 3) if len(vals) > 1 else 0.0,
                       "Số ảnh test": int(vals.support.iloc[0])})
    per_class = pd.DataFrame(pc)
    per_class.to_csv(os.path.join(T, "table_per_class.csv"), index=False)

    # ---- Confusion matrix: trung bình ± std qua các seed (cùng một tập test) ----
    cms, pair_tabs = {}, []
    for m in models:
        cms[m] = per_seed_cms(preds, m, sorted(met[met.model == m].seed))
        pair_tabs.append(confused_pairs(cms[m], PRETTY.get(m, m)))
    pairs = pd.concat(pair_tabs) if pair_tabs else pd.DataFrame()
    if len(pairs):
        pairs = pairs.sort_values(["Mô hình", "_mean"], ascending=[True, False]).drop(columns="_mean")
    pairs.to_csv(os.path.join(T, "table_confused_pairs.csv"), index=False)

    n = len(models)
    fig, axes = plt.subplots(1, n, figsize=(4.8 * n, 4.6))
    for ax, m in zip(np.atleast_1d(axes), models):
        plot_cm(ax, cms[m], f"{PRETTY.get(m, m)} (TB ± std, {len(cms[m])} seed)")
    plt.suptitle("Mỗi ô: số ảnh test trung bình mỗi seed ± std, và % của lớp thật", fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(F, "confusion_matrices.png"), dpi=150)
    plt.close()

    # ---- Hiệu năng so với chi phí tính toán ----
    mt = main_tab[main_tab._model.notna()] if "_model" in main_tab else main_tab
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    fl = mt._flops.astype(float)
    for _, r in mt.iterrows():
        ax.scatter(r._flops, r._f1, s=60, color="#4F7A4D", zorder=3)
        right = r._flops >= fl.max()          # nhãn của điểm ngoài cùng bên phải đặt sang trái để không bị cắt
        ax.annotate(r["Mô hình"], (r._flops, r._f1), textcoords="offset points",
                    xytext=(-8, 6) if right else (8, 6), ha="right" if right else "left", fontsize=9)
    ax.set_xscale("log")
    ax.set_xlim(fl.min() / 1.8, fl.max() * 1.8)
    ax.axhline(cb["macro_f1"], color="#999", ls="--", lw=1)
    ax.text(fl.min() / 1.7, cb["macro_f1"], "mốc histogram màu", va="bottom", fontsize=8, color="#666")
    ax.set_xlabel("GFLOPs / ảnh 224×224 (thang log)")
    ax.set_ylabel("Macro-F1 trên test (trung bình các seed)")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(F, "f1_vs_flops.png"), dpi=150)
    plt.close()

    # ---- Đường học (seed đầu tiên) ----
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for m in models:
        s0 = met[met.model == m].seed.min()
        h = pd.read_csv(os.path.join(R, "runs", f"{m}_seed{s0}", "history.csv"))
        ax.plot(h.epoch, h.val_macro_f1, marker=".", label=PRETTY.get(m, m))
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Macro-F1 trên validation")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(F, "learning_curves.png"), dpi=150)
    plt.close()

    # ---- Phân tích lỗi: mô hình tốt nhất ----
    best = mt.sort_values("_f1", ascending=False).iloc[0]._model
    allp = pd.concat([preds[(best, s)].assign(seed=s) for s in met[met.model == best].seed])
    allp["conf"] = allp[[f"prob_{c}" for c in CLASS_NAMES]].max(1)
    wrong = allp[allp.true_label != allp.pred_label]
    audit = (wrong.groupby(["sample_id", "true_label"])
             .agg(pred_labels=("pred_label", lambda s: "|".join(sorted(set(s)))),
                  so_seed_sai=("seed", "nunique"), conf_tb=("conf", "mean"))
             .reset_index().sort_values(["so_seed_sai", "conf_tb"], ascending=False))
    for col in ["co_tay_nguoi", "nen_chu_dao", "nhan_co_the_sai", "ghi_chu"]:
        audit[col] = ""
    tag = os.path.splitext(os.path.basename(cfg["split_csv"]))[0]
    audit, n_man = merge_manual_audit(audit, os.path.join("annotations", f"{tag}_error_audit_manual.csv"))
    print(f"Ghép nhận xét thủ công: {n_man}/{len(audit)} ảnh lỗi")
    audit.to_csv(os.path.join(T, "error_audit.csv"), index=False, encoding="utf-8-sig")

    show_err = audit.head(24)
    if len(show_err):
        cols = 6
        rws = int(np.ceil(len(show_err) / cols))
        fig, axes = plt.subplots(rws, cols, figsize=(2.6 * cols, 2.9 * rws))
        for ax in np.atleast_1d(axes).ravel():
            ax.axis("off")
        for ax, (_, r) in zip(np.atleast_1d(axes).ravel(), show_err.iterrows()):
            ax.imshow(Image.open(os.path.join(args.data_root, r.sample_id)).convert("RGB").resize((256, 256)))
            ax.set_title(f"thật: {r.true_label}\nđoán: {r.pred_labels} ({r.so_seed_sai} seed)", fontsize=7)
        plt.suptitle(f"Ảnh test bị {PRETTY.get(best, best)} đoán sai (xếp theo số seed sai, độ tự tin)", fontsize=10)
        plt.tight_layout()
        plt.savefig(os.path.join(F, "error_gallery.png"), dpi=130)
        plt.close()

    # ---- Grad-CAM ----
    gm = cfg.get("gradcam_model", "resnet18")
    ck = os.path.join(R, "checkpoints", f"{gm}.pt")
    if os.path.exists(ck):
        model = build_model(gm, cfg["models"][gm], pretrained_override=False)
        model.load_state_dict(torch.load(ck, map_location="cpu"))
        cam = GradCAM(model, gradcam_layer(gm, model))
        s0 = met[met.model == gm].seed.min()
        p0 = preds[(gm, s0)]
        pick = []
        for c in CLASS_NAMES:
            sub = p0[p0.true_label == c]
            pick += list(sub[sub.pred_label == c].sample_id.head(2)) + list(sub[sub.pred_label != c].sample_id.head(1))
        mean, std = torch.tensor(IMAGENET_MEAN).view(3, 1, 1), torch.tensor(IMAGENET_STD).view(3, 1, 1)
        fig, axes = plt.subplots(len(pick) // 6 + (len(pick) % 6 > 0), 6, figsize=(15.6, 2.9 * (len(pick) // 6 + 1)))
        for ax in np.atleast_1d(axes).ravel():
            ax.axis("off")
        for ax, sid in zip(np.atleast_1d(axes).ravel(), pick):
            img = np.asarray(Image.open(os.path.join(args.data_root, sid)).convert("RGB").resize((224, 224)))
            x = ((torch.from_numpy(img).permute(2, 0, 1).float() / 255 - mean) / std)[None]
            heat, cls = cam(x)
            ax.imshow(overlay(img, heat))
            true = p0.set_index("sample_id").loc[sid, "true_label"]
            ax.set_title(f"true: {true}\npred: {CLASS_NAMES[cls]}", fontsize=8,
                         color="black" if CLASS_NAMES[cls] == true else "#b00020")
        plt.suptitle(f"Grad-CAM của {PRETTY.get(gm, gm)} (seed {s0}): vùng đỏ = vùng mô hình dựa vào", fontsize=10)
        plt.tight_layout()
        plt.savefig(os.path.join(F, "gradcam.png"), dpi=130)
        plt.close()

    # ---- Tóm tắt dạng Markdown ----
    with open(os.path.join(R, "results_summary.md"), "w", encoding="utf-8") as f:
        f.write("# Kết quả Midterm GVLiD (sinh tự động bởi make_report.py)\n\n")
        f.write(f"Môi trường: {json.dumps(json.load(open(os.path.join(R, 'env.json'))), ensure_ascii=False)}\n\n")
        f.write("## Kết quả chính (test, trung bình ± độ lệch chuẩn qua các seed)\n\n")
        f.write(show.to_markdown(index=False) + "\n\n")
        f.write("## Theo từng lớp\n\n" + per_class.to_markdown(index=False) + "\n\n")
        f.write("## Các cặp nhầm lẫn\n\n" + (pairs.to_markdown(index=False) if len(pairs) else "(không có)") + "\n\n")
        f.write(f"Mô hình tốt nhất theo macro-F1: {PRETTY.get(best, best)}. "
                f"{len(audit)} ảnh test bị đoán sai ít nhất 1 seed, xem tables/error_audit.csv.\n")
    print(open(os.path.join(R, "results_summary.md"), encoding="utf-8").read())


if __name__ == "__main__":
    main()

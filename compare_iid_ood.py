"""
Final - RQ1: so sánh IID (Midterm) với OOD theo vườn. Mọi bảng và hình sinh từ code.

    python compare_iid_ood.py --iid results --ood results_ood --data-root /content/data --out results_final
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import kendalltau

from make_report import ORDER, PRETTY, load_runs
from src.confusion import merge_manual_audit, per_seed_cms, plot_cm
from src.data import CLASS_NAMES


def ms(s):
    return f"{s.mean():.3f} ± {s.std(ddof=1):.3f}" if len(s) > 1 else f"{s.mean():.3f}"


def per_class_f1(met):
    rows = []
    for _, r in met.iterrows():
        for c in CLASS_NAMES:
            rows.append({"model": r.model, "seed": r.seed, "cls": c, "f1": r.per_class[c]["f1"]})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iid", default="results")
    ap.add_argument("--ood", default="results_ood")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", default="results_final")
    ap.add_argument("--n-audit", type=int, default=24)
    args = ap.parse_args()
    T, F = os.path.join(args.out, "tables"), os.path.join(args.out, "figures")
    os.makedirs(T, exist_ok=True)
    os.makedirs(F, exist_ok=True)

    mi, pi = load_runs(args.iid)
    mo, po = load_runs(args.ood)
    models = [m for m in ORDER if m in set(mi.model) & set(mo.model)]

    # ---- Bảng RQ1: F1_IID, F1_OOD, ΔF1 ----
    rows = []
    for m in models:
        a, b = mi[mi.model == m].set_index("seed"), mo[mo.model == m].set_index("seed")
        seeds = sorted(set(a.index) & set(b.index))
        d = a.loc[seeds, "macro_f1"] - b.loc[seeds, "macro_f1"]
        rows.append({"Mô hình": PRETTY[m], "F1_IID": ms(a.macro_f1), "F1_OOD": ms(b.macro_f1),
                     "ΔF1 = IID − OOD": ms(d), "Acc_IID": ms(a.accuracy), "Acc_OOD": ms(b.accuracy),
                     "_iid": a.macro_f1.mean(), "_ood": b.macro_f1.mean(), "_model": m})
    rq = pd.DataFrame(rows)
    rq["Hạng IID"] = rq._iid.rank(ascending=False).astype(int)
    rq["Hạng OOD"] = rq._ood.rank(ascending=False).astype(int)
    rq.drop(columns=[c for c in rq if c.startswith("_")]).to_csv(os.path.join(T, "rq1_iid_vs_ood.csv"), index=False)
    tau, p = kendalltau(rq._iid, rq._ood)

    # ---- ΔF1 theo lớp ----
    fi, fo = per_class_f1(mi), per_class_f1(mo)
    pc = (fi.groupby(["model", "cls"]).f1.mean().rename("F1_IID").to_frame()
          .join(fo.groupby(["model", "cls"]).f1.mean().rename("F1_OOD")))
    pc["ΔF1"] = pc.F1_IID - pc.F1_OOD
    pc = pc.reset_index()
    pc["model"] = pc.model.map(PRETTY)
    pc.round(3).to_csv(os.path.join(T, "rq1_per_class_delta.csv"), index=False)

    # ---- Hình 1: macro-F1 IID và OOD theo mô hình ----
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = np.arange(len(models))
    for k, (res, lab, col) in enumerate([(mi, "IID (Midterm)", "#A4C3A2"), (mo, "OOD theo vườn", "#3F6640")]):
        g = [res[res.model == m].macro_f1 for m in models]
        bars = ax.bar(x + (k - 0.5) * 0.36, [s.mean() for s in g], 0.36, yerr=[s.std(ddof=1) for s in g],
                      capsize=3, label=lab, color=col)
        ax.bar_label(bars, labels=[f"{s.mean():.3f}" for s in g], fontsize=8, padding=2)
    ax.set_xticks(x, [PRETTY[m] for m in models])
    lo = min(mi.macro_f1.min(), mo.macro_f1.min())
    ax.set_ylim(max(0, lo - 0.08), 1.0)
    ax.set_ylabel("Macro-F1 trên test (trung bình ± std, 3 seed)")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(f"IID và OOD theo vườn (Kendall τ thứ hạng = {tau:.2f})", fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(F, "rq1_iid_vs_ood.png"), dpi=150)
    plt.close()

    # ---- Hình 2: ΔF1 theo lớp ----
    piv = pc.pivot(index="cls", columns="model", values="ΔF1").reindex(CLASS_NAMES)
    piv = piv[[PRETTY[m] for m in models]]
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    piv.plot.bar(ax=ax, width=0.8, color=["#dfe7de", "#bcd3ba", "#86a985", "#3F6640"][:len(models)])
    ax.axhline(0, color="#333", lw=0.8)
    ax.set_xlabel("")
    ax.set_ylabel("ΔF1 = F1_IID − F1_OOD (dương = giảm khi sang vườn mới)")
    ax.tick_params(axis="x", rotation=0)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(F, "rq1_per_class_delta.png"), dpi=150)
    plt.close()

    # ---- Hình 3: confusion matrix IID và OOD của mô hình tốt nhất trên OOD (TB ± std qua seed) ----
    best = rq.sort_values("_ood", ascending=False).iloc[0]._model
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))
    for ax, (res, preds, name) in zip(axes, [(mi, pi, "IID"), (mo, po, "OOD theo vườn")]):
        cms = per_seed_cms(preds, best, sorted(res[res.model == best].seed))
        plot_cm(ax, cms, f"{PRETTY[best]}: {name} (TB ± std, {len(cms)} seed)")
    plt.suptitle("Mỗi ô: số ảnh test trung bình mỗi seed ± std, và % của lớp thật", fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(F, "rq1_confusion_iid_vs_ood.png"), dpi=150)
    plt.close()

    # ---- Bảng kiểm tra thủ công: ≥ 20 ảnh test OOD bị đoán sai (gộp mọi mô hình) ----
    allp = pd.concat([po[(m, s)].assign(model=PRETTY[m], seed=s)
                      for m in models for s in mo[mo.model == m].seed])
    allp["conf"] = allp[[f"prob_{c}" for c in CLASS_NAMES]].max(axis=1)
    wrong = allp[allp.true_label != allp.pred_label]
    audit = (wrong.groupby(["sample_id", "true_label"])
             .agg(du_doan=("pred_label", lambda s: s.value_counts().index[0]),
                  so_lan_sai=("seed", "size"),
                  so_mo_hinh_sai=("model", "nunique"),
                  do_tu_tin_tb=("conf", "mean"))
             .reset_index().sort_values(["so_mo_hinh_sai", "so_lan_sai", "do_tu_tin_tb"], ascending=False))
    audit = audit.rename(columns={"du_doan": "pred_labels"})
    audit, n_man = merge_manual_audit(audit, os.path.join("annotations", "split_ood_vineyard_error_audit_manual.csv"))
    audit = audit.rename(columns={"pred_labels": "du_doan"})
    print(f"Ghép nhận xét thủ công: {n_man}/{len(audit)} ảnh lỗi OOD")
    audit.to_csv(os.path.join(T, "ood_error_audit.csv"), index=False, encoding="utf-8-sig")
    show = audit.head(args.n_audit).reset_index(drop=True)
    if len(show):
        cols = 6
        rws = int(np.ceil(len(show) / cols))
        fig, axes = plt.subplots(rws, cols, figsize=(2.7 * cols, 3.0 * rws))
        for ax in np.atleast_1d(axes).ravel():
            ax.axis("off")
        for ax, (i, r) in zip(np.atleast_1d(axes).ravel(), show.iterrows()):
            ax.imshow(Image.open(os.path.join(args.data_root, r.sample_id)).convert("RGB").resize((256, 256)))
            ax.set_title(f"#{i + 1} thật: {r.true_label}\nđoán: {r.du_doan} ({r.so_mo_hinh_sai}/{len(models)} mô hình)",
                         fontsize=7)
        plt.suptitle("Ảnh test OOD bị đoán sai nhiều nhất (để kiểm tra thủ công)", fontsize=10)
        plt.tight_layout()
        plt.savefig(os.path.join(F, "ood_error_audit_gallery.png"), dpi=120)
        plt.close()

    # ---- Tóm tắt ----
    with open(os.path.join(args.out, "rq1_summary.md"), "w", encoding="utf-8") as f:
        f.write("# RQ1: IID và OOD theo vườn\n\n")
        f.write(rq.drop(columns=[c for c in rq if c.startswith("_")]).to_markdown(index=False) + "\n\n")
        f.write(f"Kendall τ giữa thứ hạng IID và OOD: {tau:.3f} (p = {p:.3f}, {len(models)} mô hình)\n\n")
        f.write("## ΔF1 theo lớp\n\n" + pc.round(3).to_markdown(index=False) + "\n\n")
        f.write(f"Mô hình tốt nhất trên OOD: {PRETTY[best]}. "
                f"{len(audit)} ảnh test OOD bị đoán sai ít nhất 1 lần; {min(len(audit), args.n_audit)} ảnh "
                f"đầu trong tables/ood_error_audit.csv dùng để kiểm tra thủ công.\n")
    print(open(os.path.join(args.out, "rq1_summary.md"), encoding="utf-8").read())


if __name__ == "__main__":
    main()

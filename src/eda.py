"""
EDA cho báo cáo: bảng tóm tắt dataset và hình ảnh mẫu, sinh hoàn toàn từ code.
Chạy SAU src/prepare_split.py (cần meta_groups.csv và split_gvlid_clean.csv của nó).

    python src/eda.py <thu_muc_data> <thu_muc_output_cua_prepare_split> [thu_muc_eda]

Đầu ra:
    tables/eda_dataset_summary.csv   file gốc, ảnh khác nhau, bản trùng, xung đột nhãn, ảnh sạch, train/val/test
    tables/eda_image_properties.csv  kích thước, chế độ màu, dung lượng file
    figures/eda_counts.png           số ảnh mỗi lớp trước và sau làm sạch
    figures/eda_samples.png          5 ảnh mẫu mỗi lớp (lấy ngẫu nhiên từ tập sạch, seed 42)
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ORDER = ["healthy", "Black rot", "esca", "leaf blight"]
SEED = 42


def main(data_root, prep_dir, out_dir="eda"):
    T, F = os.path.join(out_dir, "tables"), os.path.join(out_dir, "figures")
    os.makedirs(T, exist_ok=True)
    os.makedirs(F, exist_ok=True)
    g = pd.read_csv(os.path.join(prep_dir, "meta_groups.csv"))
    sp = pd.read_csv(os.path.join(prep_dir, "split_gvlid_clean.csv"))

    # ---- Bảng tóm tắt dataset ----
    rows = []
    for c in ORDER:
        d = g[g.cls == c]
        s = sp[sp.cls == c]
        rows.append({"Lớp": c, "File gốc": len(d), "Ảnh khác nhau": d.group.nunique(),
                     "File trùng (bỏ)": len(d) - d.group.nunique(),
                     "Ảnh bị gán 2 nhãn (bỏ)": d[d.ncls > 1].group.nunique(),
                     "Ảnh sạch": len(s), "% file giữ lại": round(100 * len(s) / len(d), 1),
                     "Train": int((s.split == "train").sum()), "Val": int((s.split == "val").sum()),
                     "Test": int((s.split == "test").sum())})
    tab = pd.DataFrame(rows)
    tot = tab.drop(columns="Lớp").sum()
    tot["% file giữ lại"] = round(100 * tot["Ảnh sạch"] / tot["File gốc"], 1)
    tot["Ảnh khác nhau"] = g.group.nunique()                     # cụm trùng giữa 2 lớp chỉ tính 1 lần
    tot["Ảnh bị gán 2 nhãn (bỏ)"] = g[g.ncls > 1].group.nunique()
    tot["File trùng (bỏ)"] = len(g) - g.group.nunique()           # gồm cả bản sao nằm ở lớp khác
    tab = pd.concat([tab, pd.DataFrame([{"Lớp": "Tổng", **tot.to_dict()}])], ignore_index=True)
    num = [c for c in tab.columns if c not in ("Lớp", "% file giữ lại")]
    tab[num] = tab[num].astype(int)
    tab["Tỉ lệ lớp (sạch, %)"] = (100 * tab["Ảnh sạch"] / len(sp)).round(1)
    tab.to_csv(os.path.join(T, "eda_dataset_summary.csv"), index=False, encoding="utf-8-sig")
    print(tab.to_string(index=False))

    # ---- Thuộc tính ảnh ----
    props = (g.assign(size=g.w.astype(str) + "×" + g.h.astype(str))
             .groupby("cls").agg(**{"Kích thước": ("size", lambda x: ", ".join(sorted(set(x)))),
                                    "Chế độ màu": ("mode", lambda x: ", ".join(sorted(set(x)))),
                                    "Dung lượng TB (KB)": ("bytes", lambda x: round(x.mean() / 1024)),
                                    "Dung lượng min–max (KB)": ("bytes", lambda x: f"{x.min() // 1024}–{x.max() // 1024}")})
             .reindex(ORDER).reset_index().rename(columns={"cls": "Lớp"}))
    props.to_csv(os.path.join(T, "eda_image_properties.csv"), index=False, encoding="utf-8-sig")

    # ---- Hình 1: số ảnh trước và sau làm sạch ----
    fig, ax = plt.subplots(figsize=(10, 5.2))
    x, w = np.arange(len(ORDER)), 0.27
    body = tab[tab["Lớp"] != "Tổng"].set_index("Lớp").loc[ORDER]
    for k, (col, lab, colr) in enumerate([("File gốc", f"Original files ({len(g):,})", "#d5dcd4"),
                                          ("Ảnh khác nhau", f"Unique images ({g.group.nunique():,})", "#A4C3A2"),
                                          ("Ảnh sạch", f"Clean, no label conflicts ({len(sp):,})", "#4F7A4D")]):
        b = ax.bar(x + (k - 1) * w, body[col].values, w, label=lab, color=colr)
        ax.bar_label(b, fontsize=10)
    ax.set_xticks(x, ORDER)
    ax.set_ylabel("Images")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(F, "eda_counts.png"), dpi=150)
    plt.close()

    # ---- Hình 2: ảnh mẫu từng lớp ----
    n = 5
    fig, axes = plt.subplots(len(ORDER), n, figsize=(2.4 * n, 2.5 * len(ORDER)))
    for i, c in enumerate(ORDER):
        pick = sp[sp.cls == c].sample(n, random_state=SEED).relpath
        for j, rel in enumerate(pick):
            ax = axes[i, j]
            ax.imshow(Image.open(os.path.join(data_root, rel)).convert("RGB").resize((256, 256)))
            ax.set_xticks([])
            ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(c, fontsize=12)
    plt.suptitle("5 random clean images per class (seed 42)", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(F, "eda_samples.png"), dpi=130)
    plt.close()


if __name__ == "__main__":
    main(*sys.argv[1:4])

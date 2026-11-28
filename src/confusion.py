"""Confusion matrix theo từng seed: trung bình ± độ lệch chuẩn (số ảnh) và % theo hàng."""
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from src.data import CLASS_NAMES


def per_seed_cms(preds, model, seeds):
    """Mảng (số seed, 4, 4): confusion matrix của từng seed trên cùng tập test."""
    return np.stack([confusion_matrix(preds[(model, s)].true_label, preds[(model, s)].pred_label,
                                      labels=CLASS_NAMES) for s in seeds])


def plot_cm(ax, cms, title):
    """Ô = số ảnh trung bình mỗi seed ± std, kèm % của lớp thật (trung bình qua seed)."""
    mean, std = cms.mean(0), cms.std(0, ddof=1) if len(cms) > 1 else np.zeros(cms.shape[1:])
    row = cms.sum(2, keepdims=True).clip(min=1)
    pct = (cms / row).mean(0)
    ax.imshow(pct, cmap="Greens", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            txt = f"{mean[i, j]:.1f} ± {std[i, j]:.1f}\n{pct[i, j]:.0%}" if len(cms) > 1 else f"{mean[i, j]:.0f}\n{pct[i, j]:.0%}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8, color="white" if pct[i, j] > 0.5 else "black")
    ax.set_xticks(range(4), CLASS_NAMES, rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(4), CLASS_NAMES, fontsize=8)
    ax.set_xlabel("Dự đoán (predicted)")
    ax.set_ylabel("Thật (true)")
    ax.set_title(title, fontsize=10)


def confused_pairs(cms, model_name):
    """Bảng các cặp nhầm: số ảnh trung bình mỗi seed ± std và % của lớp thật."""
    rows, n = [], len(cms)
    support = cms[0].sum(1)
    for i, a in enumerate(CLASS_NAMES):
        for j, b in enumerate(CLASS_NAMES):
            v = cms[:, i, j]
            if i != j and v.sum():
                rows.append({"Mô hình": model_name, "Lớp thật": a, "Dự đoán": b,
                             "Số ảnh / seed (TB ± std)": f"{v.mean():.1f} ± {v.std(ddof=1) if n > 1 else 0:.1f}",
                             "% của lớp thật": round(100 * v.mean() / support[i], 1),
                             "Số ảnh test của lớp": int(support[i]), "_mean": v.mean()})
    return pd.DataFrame(rows)


def merge_manual_audit(audit, path):
    """Ghép nhận xét kiểm tra thủ công (file CSV) vào bảng lỗi mới sinh.

    Khớp theo sample_id nếu file có cột đó; nếu không, khớp theo thứ tự (rank) và kiểm tra
    lớp thật + dự đoán trùng nhau, để không gán nhầm nhận xét khi kết quả thay đổi.
    """
    import os
    if not os.path.exists(path):
        return audit, 0
    man = pd.read_csv(path, dtype=str, encoding="utf-8-sig").fillna("")
    note_cols = [c for c in man.columns if c not in ("sample_id", "rank", "true_label", "pred_labels")]
    audit = audit.reset_index(drop=True).copy()
    for c in note_cols:
        audit[c] = ""
    matched = 0
    for _, m in man.iterrows():
        if m.get("sample_id", ""):
            idx = audit.index[audit.sample_id == m.sample_id]
        else:
            k = int(m["rank"]) - 1
            ok = k < len(audit) and audit.loc[k, "true_label"] == m.true_label and \
                audit.loc[k, "pred_labels"] == m.pred_labels
            idx = [k] if ok else []
        for k in idx:
            for c in note_cols:
                audit.loc[k, c] = m[c]
            matched += 1
    return audit, matched

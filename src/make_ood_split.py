"""
Final - RQ1: tạo split OOD theo vườn (Location.Vineyard) từ tập sạch 2.044 ảnh.

Train / val / test là 3 nhóm vườn tách rời hoàn toàn (không vườn nào nằm ở 2 tập).
Chọn phân nhóm bằng tìm kiếm ngẫu nhiên có seed cố định: trong 20.000 cách gán vườn,
giữ cách có tỉ lệ ~70/15/15 và phân bố lớp ở val/test gần với toàn bộ dữ liệu nhất,
với điều kiện mỗi lớp có ít nhất MIN_PER_CLASS ảnh trong val và test.

    python src/make_ood_split.py splits/split_gvlid_clean.csv <metadata.json> splits/split_ood_vineyard.csv
"""
import json
import sys

import numpy as np
import pandas as pd

SEED, TRIALS, MIN_PER_CLASS = 42, 20000, 10
TARGET = {"train": 0.70, "val": 0.15, "test": 0.15}


def main(clean_csv, meta_json, out_csv):
    df = pd.read_csv(clean_csv)
    md = pd.json_normalize(json.load(open(meta_json, encoding="utf-8"))).set_index("image_filename")
    df["vineyard"] = md.reindex(df.relpath.str.split("/", n=1).str[1])["Location.Vineyard"].values
    assert df.vineyard.notna().all()
    tab = pd.crosstab(df.vineyard, df.cls)
    vines, classes = tab.index.to_numpy(), tab.columns
    overall = tab.sum() / tab.values.sum()
    rng = np.random.default_rng(SEED)
    best, best_score = None, np.inf
    for _ in range(TRIALS):
        perm = rng.permutation(len(vines))
        sizes = tab.sum(axis=1).to_numpy()[perm].cumsum() / tab.values.sum()
        n_tr = np.searchsorted(sizes, TARGET["train"]) + 1
        n_va = np.searchsorted(sizes, TARGET["train"] + TARGET["val"]) + 1
        parts = {"train": perm[:n_tr], "val": perm[n_tr:n_va], "test": perm[n_va:]}
        if min(len(p) for p in parts.values()) == 0:
            continue
        counts = {k: tab.iloc[v].sum() for k, v in parts.items()}
        if min(counts["val"].min(), counts["test"].min()) < MIN_PER_CLASS:
            continue
        score = sum(abs(counts[k].sum() / tab.values.sum() - TARGET[k]) for k in parts)
        score += sum(np.abs(counts[k] / counts[k].sum() - overall).sum() for k in ("val", "test"))
        if score < best_score:
            best, best_score = parts, score
    assign = {vines[i]: k for k, idx in best.items() for i in idx}
    df["split"] = df.vineyard.map(assign)
    df[["relpath", "cls", "split", "vineyard", "group", "md5"]].sort_values(["split", "cls", "relpath"]) \
        .to_csv(out_csv, index=False)

    # Kiểm tra tính hợp lệ
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        assert not set(df[df.split == a].vineyard) & set(df[df.split == b].vineyard)
        assert not set(df[df.split == a].group) & set(df[df.split == b].group)
    print("Vườn mỗi tập:", {k: sorted(df[df.split == k].vineyard.unique(), key=lambda s: int(s.split('_')[1]))
                            for k in ("train", "val", "test")})
    print(pd.crosstab(df.cls, df.split, margins=True)[["train", "val", "test", "All"]])
    print((pd.crosstab(df.cls, df.split, normalize="columns") * 100).round(1)[["train", "val", "test"]])


if __name__ == "__main__":
    main(*sys.argv[1:4])

"""
GVLiD - phân tích trùng lặp và chia train/val/test không rò rỉ.

Cách dùng:
    pip install pillow imagehash pandas numpy scikit-learn
    python gvlid_prepare.py <thu_muc_data> [thu_muc_output]

<thu_muc_data> chứa 4 thư mục lớp: "Black rot", "esca", "healthy", "leaf blight".
Output:
    meta_groups.csv       - mỗi file: lớp, md5, phash, id cụm trùng, cụm có bị gán 2 nhãn không
    split_gvlid_clean.csv - relpath, cls, split (train/val/test)
    excluded_files.csv    - file bị loại và lý do
"""
import hashlib
import os
import sys

import imagehash
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

SEED = 42
HAMMING_THRESHOLD = 10  # pHash 64 bit; các cặp trùng có khoảng cách <= 6, cặp khác nhau >= 12


def collect(root):
    rows = []
    for cls in sorted(os.listdir(root)):
        d = os.path.join(root, cls)
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            p = os.path.join(d, fn)
            with open(p, "rb") as f:
                b = f.read()
            im = Image.open(p)
            w, h = im.size
            rows.append(dict(cls=cls, file=fn, relpath=f"{cls}/{fn}", bytes=len(b),
                             md5=hashlib.md5(b).hexdigest(), w=w, h=h, mode=im.mode,
                             phash=str(imagehash.phash(im.convert("RGB")))))
    return pd.DataFrame(rows)


def cluster(df):
    bits = np.stack([np.array(list(bin(int(h, 16))[2:].zfill(64)), dtype=np.uint8) for h in df.phash])
    n = len(df)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(n):  # so sánh từng hàng để tiết kiệm RAM
        dist = (bits[i + 1:] != bits[i]).sum(1)
        for j in np.where(dist <= HAMMING_THRESHOLD)[0] + i + 1:
            parent[find(i)] = find(j)
    df["group"] = [find(i) for i in range(n)]
    g = df.groupby("group").cls.agg(ncls="nunique", classes=lambda s: "|".join(sorted(set(s))))
    return df.merge(g, left_on="group", right_index=True)


def leakage_naive(df, seeds=range(10)):
    out = []
    for s in seeds:
        tr, tmp = train_test_split(df, test_size=0.30, stratify=df.cls, random_state=s)
        _, te = train_test_split(tmp, test_size=0.50, stratify=tmp.cls, random_state=s)
        leak = te.group.isin(set(tr.group))
        out.append(leak.groupby(te.cls).mean().to_dict() | {"ALL": leak.mean()})
    return pd.DataFrame(out).mean()


def main(root, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    df = cluster(collect(root))
    df.to_csv(os.path.join(out_dir, "meta_groups.csv"), index=False)

    print("Số file mỗi lớp:\n", df.cls.value_counts().sort_index())
    print("Kích thước ảnh:", df.groupby(["w", "h"]).size().to_dict(), "| mode:", df["mode"].unique())
    print("Ảnh khác nhau mỗi lớp:\n", df.groupby("cls").group.nunique())
    print("Tổng cụm:", df.group.nunique(), "| cụm bị gán nhiều nhãn:", df[df.ncls > 1].group.nunique())
    print(df[df.ncls > 1].drop_duplicates("group").classes.value_counts())
    print("Rò rỉ khi chia ngẫu nhiên theo file (tỉ lệ ảnh test có bản sao trong train):\n",
          leakage_naive(df).round(3))

    clean = df[df.ncls == 1].sort_values("relpath").drop_duplicates("group")
    tr, tmp = train_test_split(clean, test_size=0.30, stratify=clean.cls, random_state=SEED)
    va, te = train_test_split(tmp, test_size=0.50, stratify=tmp.cls, random_state=SEED)
    assert not (set(tr.group) & set(va.group)) and not (set(tr.group) & set(te.group)) \
        and not (set(va.group) & set(te.group))
    split = pd.concat([tr.assign(split="train"), va.assign(split="val"), te.assign(split="test")])
    split[["relpath", "cls", "split", "group", "md5"]].sort_values(["split", "cls", "relpath"]) \
        .to_csv(os.path.join(out_dir, "split_gvlid_clean.csv"), index=False)
    print(pd.crosstab(split.cls, split.split, margins=True)[["train", "val", "test", "All"]])

    conflict = df[df.ncls > 1].assign(reason="cùng ảnh nằm ở các lớp: " + df.classes)
    dup = df[(df.ncls == 1) & (~df.relpath.isin(clean.relpath))].assign(reason="bản sao trùng lặp")
    pd.concat([conflict, dup])[["relpath", "cls", "group", "reason"]].sort_values("relpath") \
        .to_csv(os.path.join(out_dir, "excluded_files.csv"), index=False)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "gvlid_out")

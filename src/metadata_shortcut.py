"""
GVLiD - kiểm tra metadata và baseline shortcut theo màu.
Chạy SAU gvlid_prepare.py.

    python gvlid_metadata_shortcut.py <thu_muc_data> <metadata.json> [thu_muc_output]

Dùng meta_groups.csv và split_gvlid_clean.csv trong thu_muc_output (mặc định gvlid_out).
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import chi2_contingency
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LIGHT, WEATHER = "Environmental_Conditions.Lighting", "Environmental_Conditions.Weather"
VINEYARD, TIME = "Location.Vineyard", "Environmental_Conditions.Time_of_Capture"
DEVICE = "Device_Specifications.Device_Name"


def metadata_report(groups, meta_path):
    md = pd.json_normalize(json.load(open(meta_path, encoding="utf-8")))
    x = groups.merge(md, left_on="file", right_on="image_filename", how="left")
    print("Khớp tên file:", x.Image_ID.notna().sum(), "/", len(x))
    print("\nNhãn thư mục vs Disease_Type trong metadata:\n", pd.crosstab(x.cls, x.Disease_Type))
    print("\nThiết bị:", x[DEVICE].value_counts().to_dict())
    print("Ngày chụp:", x[TIME].str[:10].value_counts().to_dict())
    print("Số vườn:", x[VINEYARD].nunique())
    for c in [LIGHT, WEATHER, VINEYARD]:
        print(f"chi2 {c} ~ lớp: p = {chi2_contingency(pd.crosstab(x[c], x.cls))[1]:.3f}")
    multi = x[x.groupby("group").file.transform("size") > 1]
    n = multi.group.nunique()
    for c in [VINEYARD, TIME, LIGHT, WEATHER, DEVICE]:
        k = (multi.groupby("group")[c].nunique() > 1).sum()
        print(f"Cụm ảnh giống hệt có {c} khác nhau: {k}/{n}")


def color_features(path):
    im = Image.open(path).convert("RGB").resize((128, 128))
    hsv = np.asarray(im.convert("HSV")).reshape(-1, 3)
    rgb = np.asarray(im).reshape(-1, 3)
    hists = [np.histogram(hsv[:, k], bins=16, range=(0, 256), density=True)[0] for k in range(3)]
    return np.concatenate(hists + [rgb.mean(0) / 255, rgb.std(0) / 255])


def color_baseline(split, root):
    X = np.stack([color_features(os.path.join(root, p)) for p in split.relpath])
    tr, te = (split.split == "train").values, (split.split == "test").values
    model = make_pipeline(StandardScaler(),
                          LogisticRegression(max_iter=3000, class_weight="balanced"))
    model.fit(X[tr], split.cls[tr])
    pred = model.predict(X[te])
    print(f"\nBaseline histogram màu: acc = {accuracy_score(split.cls[te], pred):.3f}, "
          f"macro-F1 = {f1_score(split.cls[te], pred, average='macro'):.3f}")
    print(classification_report(split.cls[te], pred, digits=3))


if __name__ == "__main__":
    root, meta_path = sys.argv[1], sys.argv[2]
    out = sys.argv[3] if len(sys.argv) > 3 else "gvlid_out"
    metadata_report(pd.read_csv(os.path.join(out, "meta_groups.csv")), meta_path)
    color_baseline(pd.read_csv(os.path.join(out, "split_gvlid_clean.csv")), root)

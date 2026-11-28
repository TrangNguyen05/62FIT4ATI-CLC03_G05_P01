"""Đọc split, cache ảnh đã resize vào RAM, Dataset và transform."""
import json
import os

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import v2

# Thứ tự nhãn theo đề bài: 0 Healthy, 1 Black Rot, 2 Esca, 3 Leaf Blight
CLASS_NAMES = ["healthy", "black_rot", "esca", "leaf_blight"]
FOLDER_TO_LABEL = {"healthy": 0, "Black rot": 1, "esca": 2, "leaf blight": 3}
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def load_split(split_csv):
    df = pd.read_csv(split_csv)
    df["label"] = df.cls.map(FOLDER_TO_LABEL)
    assert df.label.notna().all(), "Tên thư mục lớp không khớp"
    return df


def build_cache(df, data_root, cache_path, size=256):
    """Resize mọi ảnh trong split về size x size một lần, lưu .npy (uint8, N x H x W x 3)."""
    if os.path.exists(cache_path):
        arr = np.load(cache_path, mmap_mode=None)
        if len(arr) == len(df):
            return arr
    arr = np.zeros((len(df), size, size, 3), dtype=np.uint8)
    for i, rel in enumerate(df.relpath):
        with Image.open(os.path.join(data_root, rel)) as im:
            arr[i] = np.asarray(im.convert("RGB").resize((size, size), Image.BICUBIC))
    np.save(cache_path, arr)
    return arr


def load_domains(meta_json, relpaths):
    """Lấy thiết bị và ánh sáng từ metadata.json (dùng cho cột domain_* của file dự đoán)."""
    if not meta_json or not os.path.exists(meta_json):
        return pd.DataFrame({"domain_device": "unknown", "domain_lighting": "unknown",
                             "domain_vineyard": "unknown"}, index=relpaths)
    md = pd.json_normalize(json.load(open(meta_json, encoding="utf-8")))
    md = md.set_index("image_filename")
    files = [r.split("/", 1)[1] for r in relpaths]
    out = pd.DataFrame({
        "domain_device": md.reindex(files)["Device_Specifications.Device_Name"].values,
        "domain_lighting": md.reindex(files)["Environmental_Conditions.Lighting"].values,
        "domain_vineyard": md.reindex(files)["Location.Vineyard"].values,
    }, index=relpaths)
    return out.fillna("unknown")


def make_transforms(input_size):
    norm = [v2.ToDtype(torch.float32, scale=True), v2.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    train = v2.Compose([
        v2.RandomResizedCrop(input_size, scale=(0.6, 1.0), antialias=True),
        v2.RandomHorizontalFlip(),
        v2.RandomVerticalFlip(),
        v2.RandomRotation(15),
        *norm,
    ])
    evaluate = v2.Compose([v2.Resize(input_size, antialias=True), *norm])
    return train, evaluate


class CachedImages(Dataset):
    def __init__(self, images, labels, transform):
        self.images, self.labels, self.transform = images, np.asarray(labels), transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        x = torch.from_numpy(self.images[i]).permute(2, 0, 1).contiguous()  # uint8 CHW
        return self.transform(x), int(self.labels[i])

"""
Phần B + C của Midterm: train 4 mô hình x các seed trên split IID cố định, lưu chỉ số và dự đoán.

    python run_experiments.py --data-root /content/data --metadata /content/metadata.json --out results
    python run_experiments.py ... --models resnet18 convnext_tiny     # chỉ chạy một số mô hình
    python run_experiments.py ... --smoke                             # chạy thử rất nhanh để kiểm tra lỗi
"""
import argparse
import json
import os
import platform
import sys
import time

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import precision_recall_fscore_support
from torch.utils.data import DataLoader

from src.data import CLASS_NAMES, CachedImages, build_cache, load_domains, load_split, make_transforms
from src.engine import class_weights, predict, set_seed, summarize, train_model
from src.models import build_model
from src.profiling import count_flops, count_params, measure_latency


def env_info(cfg):
    import sklearn, timm, torchvision
    info = {"python": sys.version.split()[0], "platform": platform.platform(), "torch": torch.__version__,
            "torchvision": torchvision.__version__, "timm": timm.__version__, "sklearn": sklearn.__version__,
            "cuda_available": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "cpu_count": os.cpu_count(), "seeds": cfg["seeds"],
            "checkpoints": {k: v["timm_id"] for k, v in cfg["models"].items()},
            "checkpoint_source": "Hugging Face Hub qua timm (https://huggingface.co/timm)"}
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--data-root", required=True, help="thư mục chứa 4 thư mục lớp")
    ap.add_argument("--metadata", default=None, help="đường dẫn metadata.json")
    ap.add_argument("--out", default="results")
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--split-csv", default=None, help="ghi đè split_csv trong config (vd. split OOD)")
    ap.add_argument("--cache-dir", default=None, help="nơi lưu cache ảnh (mặc định: thư mục --out)")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    models = args.models or list(cfg["models"])
    seeds = cfg["seeds"][:1] if args.smoke else cfg["seeds"]
    os.makedirs(os.path.join(args.out, "runs"), exist_ok=True)
    os.makedirs(os.path.join(args.out, "checkpoints"), exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Thiết bị:", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "")
    json.dump(env_info(cfg), open(os.path.join(args.out, "env.json"), "w"), indent=2)

    if args.split_csv:
        cfg["split_csv"] = args.split_csv
    print("Split:", cfg["split_csv"])
    df = load_split(cfg["split_csv"])
    if args.smoke:
        df = df.groupby(["split", "label"], group_keys=False).head(4).reset_index(drop=True)
    cache_dir = args.cache_dir or args.out
    os.makedirs(cache_dir, exist_ok=True)
    tag = os.path.splitext(os.path.basename(cfg["split_csv"]))[0]
    cache_path = os.path.join(cache_dir, f"cache_{tag}_{cfg['image_cache_size']}_{len(df)}.npy")
    t0 = time.time()
    images = build_cache(df, args.data_root, cache_path, cfg["image_cache_size"])
    print(f"Cache ảnh: {images.shape} trong {time.time() - t0:.0f}s")
    domains = load_domains(args.metadata, df.relpath.tolist())

    tf_train, tf_eval = make_transforms(cfg["input_size"])
    idx = {s: np.where(df.split.values == s)[0] for s in ["train", "val", "test"]}
    labels = df.label.values
    ds = {s: CachedImages(images[idx[s]], labels[idx[s]], tf_train if s == "train" else tf_eval)
          for s in idx}
    weights = class_weights(labels[idx["train"]]) if cfg["class_weighted_loss"] else None

    profile_rows = []
    for name in models:
        mcfg = cfg["models"][name]
        epochs = 1 if args.smoke else mcfg.get("epochs", cfg["epochs"])
        patience = mcfg.get("early_stopping_patience", cfg["early_stopping_patience"])
        pretrained = False if args.smoke else None
        for k, seed in enumerate(seeds):
            run_dir = os.path.join(args.out, "runs", f"{name}_seed{seed}")
            if os.path.exists(os.path.join(run_dir, "metrics.json")):
                print(f"Bỏ qua {name} seed {seed} (đã có kết quả)")
                continue
            os.makedirs(run_dir, exist_ok=True)
            print(f"\n=== {name} | seed {seed} ===")
            set_seed(seed)
            g = torch.Generator().manual_seed(seed)
            loaders = {s: DataLoader(ds[s], batch_size=cfg["batch_size"], shuffle=(s == "train"),
                                     num_workers=cfg["num_workers"], pin_memory=device.type == "cuda",
                                     generator=g if s == "train" else None)
                       for s in ds}
            model = build_model(name, mcfg, pretrained_override=pretrained)
            fit, history = train_model(model, loaders["train"], loaders["val"], device, mcfg["lr"],
                                       mcfg["weight_decay"], epochs, patience, weights,
                                       cfg["label_smoothing"], cfg["amp"])
            pd.DataFrame(history).to_csv(os.path.join(run_dir, "history.csv"), index=False)

            probs, y = predict(model, loaders["test"], device)
            pred = probs.argmax(1)
            p, r, f, s = precision_recall_fscore_support(y, pred, labels=range(4), zero_division=0)
            metrics = {"model": name, "seed": seed, **fit, **summarize(probs, y),
                       "per_class": {c: {"precision": p[i], "recall": r[i], "f1": f[i], "support": int(s[i])}
                                     for i, c in enumerate(CLASS_NAMES)}}
            json.dump(metrics, open(os.path.join(run_dir, "metrics.json"), "w"), indent=2, default=float)

            test_df = df.iloc[idx["test"]]
            out = pd.DataFrame({"sample_id": test_df.relpath.values,
                                "true_label": [CLASS_NAMES[i] for i in y],
                                "pred_label": [CLASS_NAMES[i] for i in pred],
                                **{f"prob_{c}": probs[:, i] for i, c in enumerate(CLASS_NAMES)},
                                "domain_device": domains.loc[test_df.relpath, "domain_device"].values,
                                "domain_lighting": domains.loc[test_df.relpath, "domain_lighting"].values,
                                "domain_vineyard": domains.loc[test_df.relpath, "domain_vineyard"].values})
            out.to_csv(os.path.join(run_dir, "predictions.csv"), index=False)
            print(f"  TEST acc {metrics['accuracy']:.4f} | macro-F1 {metrics['macro_f1']:.4f} | "
                  f"train {fit['train_time_s']:.0f}s")
            if k == 0:
                torch.save(model.state_dict(), os.path.join(args.out, "checkpoints", f"{name}.pt"))
                profile_rows.append({"model": name, "timm_id": mcfg["timm_id"], "params": count_params(model),
                                     "flops": count_flops(model, cfg["input_size"]),
                                     "latency_ms": measure_latency(model, device, cfg["input_size"],
                                                                   5 if args.smoke else cfg["latency_runs"]),
                                     "latency_device": torch.cuda.get_device_name(0)
                                     if device.type == "cuda" else "cpu"})
                prof_path = os.path.join(args.out, "profile.csv")
                old = pd.read_csv(prof_path) if os.path.exists(prof_path) else pd.DataFrame()
                new = pd.DataFrame(profile_rows)
                pd.concat([old[~old.model.isin(new.model)] if len(old) else old, new]) \
                    .to_csv(prof_path, index=False)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

"""Vòng train / đánh giá, chọn checkpoint tốt nhất theo macro-F1 trên tập validation."""
import copy
import random
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def class_weights(labels, num_classes=4):
    counts = np.bincount(labels, minlength=num_classes).astype(float)
    return torch.tensor(len(labels) / (num_classes * counts), dtype=torch.float32)


@torch.no_grad()
def predict(model, loader, device):
    """Trả về xác suất softmax (chưa hiệu chỉnh) và nhãn thật."""
    model.eval()
    probs, labels = [], []
    for x, y in loader:
        logits = model(x.to(device, non_blocking=True)).float()
        probs.append(torch.softmax(logits, 1).cpu())
        labels.append(y)
    return torch.cat(probs).numpy(), torch.cat(labels).numpy()


def summarize(probs, labels):
    pred = probs.argmax(1)
    return {"accuracy": accuracy_score(labels, pred), "macro_f1": f1_score(labels, pred, average="macro")}


def train_model(model, train_loader, val_loader, device, lr, weight_decay, epochs, patience,
                loss_weights=None, label_smoothing=0.0, amp=True, log=print):
    model.to(device)
    criterion = nn.CrossEntropyLoss(weight=None if loss_weights is None else loss_weights.to(device),
                                    label_smoothing=label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    use_amp = amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_f1, best_state, best_epoch, wait, history = -1.0, None, 0, 0, []
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        total, n = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += loss.item() * len(y)
            n += len(y)
        scheduler.step()
        val = summarize(*predict(model, val_loader, device))
        history.append({"epoch": epoch, "train_loss": total / n, "val_accuracy": val["accuracy"],
                        "val_macro_f1": val["macro_f1"], "elapsed_s": time.time() - t0})
        log(f"  epoch {epoch:2d} | loss {total / n:.4f} | val acc {val['accuracy']:.4f} | "
            f"val macro-F1 {val['macro_f1']:.4f}")
        if val["macro_f1"] > best_f1:
            best_f1, best_epoch, wait = val["macro_f1"], epoch, 0
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        else:
            wait += 1
            if wait >= patience:
                log(f"  early stopping ở epoch {epoch}")
                break
    train_time = time.time() - t0
    model.load_state_dict(best_state)
    return {"best_epoch": best_epoch, "best_val_macro_f1": best_f1, "train_time_s": train_time,
            "epochs_run": len(history)}, history

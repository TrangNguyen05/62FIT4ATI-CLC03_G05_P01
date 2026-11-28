"""Tạo mô hình: Simple CNN (train từ đầu) và 3 mô hình pretrained ImageNet qua timm."""
import timm
import torch.nn as nn


class SimpleCNN(nn.Module):
    """5 khối Conv3x3-BN-ReLU-MaxPool (32-64-128-256-256 kênh) + Global Average Pooling + Dropout + FC."""

    def __init__(self, num_classes=4, widths=(32, 64, 128, 256, 256), dropout=0.3):
        super().__init__()
        layers, c_in = [], 3
        for c in widths:
            layers += [nn.Conv2d(c_in, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
                       nn.MaxPool2d(2)]
            c_in = c
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout),
                                  nn.Linear(c_in, num_classes))

    def forward(self, x):
        return self.head(self.features(x))


def build_model(name, cfg, num_classes=4, pretrained_override=None):
    pretrained = cfg["pretrained"] if pretrained_override is None else pretrained_override
    if name == "simple_cnn":
        return SimpleCNN(num_classes)
    return timm.create_model(cfg["timm_id"], pretrained=pretrained, num_classes=num_classes)


def gradcam_layer(name, model):
    """Lớp tích chập cuối cùng để tính Grad-CAM."""
    if name == "resnet18":
        return model.layer4
    if name == "simple_cnn":
        return model.features
    if name == "mobilenetv3_small":
        return model.blocks
    if name == "convnext_tiny":
        return model.stages[-1]
    raise ValueError(f"Chưa hỗ trợ Grad-CAM cho {name}")

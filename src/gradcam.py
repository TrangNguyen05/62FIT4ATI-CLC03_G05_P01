"""Grad-CAM (Selvaraju et al., 2017) tối giản bằng forward/backward hook."""
import numpy as np
import torch
import torch.nn.functional as F


class GradCAM:
    def __init__(self, model, layer):
        self.model, self.acts, self.grads = model.eval(), None, None
        layer.register_forward_hook(self._save_act)
        layer.register_full_backward_hook(self._save_grad)

    def _save_act(self, module, inp, out):
        self.acts = out.detach()

    def _save_grad(self, module, grad_in, grad_out):
        self.grads = grad_out[0].detach()

    def __call__(self, x, target=None):
        """x: tensor 1 x 3 x H x W đã chuẩn hóa. Trả về (heatmap H x W trong [0, 1], lớp dự đoán)."""
        x = x.clone().requires_grad_(True)
        logits = self.model(x)
        cls = int(logits.argmax(1)) if target is None else target
        self.model.zero_grad()
        logits[0, cls].backward()
        w = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self.acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        return (cam / (cam.max() + 1e-8)).cpu().numpy(), cls


def overlay(rgb_uint8, cam, alpha=0.45):
    """Chồng heatmap (bảng màu jet) lên ảnh RGB uint8 cùng kích thước."""
    import matplotlib.cm as cm
    heat = (cm.jet(cam)[..., :3] * 255).astype(np.float32)
    return (rgb_uint8.astype(np.float32) * (1 - alpha) + heat * alpha).clip(0, 255).astype(np.uint8)

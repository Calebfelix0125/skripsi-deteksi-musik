"""Wrapper ResNet-18 untuk log-mel spectrogram.

Pretrained ImageNet + full fine-tuning. Dasar: AST (Gong et al. 2021)
melaporkan AudioSet balanced mAP 0.148 (scratch) -> 0.347 (pretrained),
dan efeknya LEBIH BESAR saat data kecil -- yang persis rezim kita.

TANPA resize ke 224x224: itu mendistorsi rasio waktu-frekuensi. ResNet-18
torchvision punya AdaptiveAvgPool2d sehingga menerima ukuran bebas, dan
karena n_segments serta segment_sec konstan, ukuran input juga konstan.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ml.config.schema import ResNetConfig


def build_resnet18(cfg: ResNetConfig):
    import torch.nn as nn
    from torchvision.models import ResNet18_Weights, resnet18

    weights = ResNet18_Weights.IMAGENET1K_V1 if cfg.pretrained else None
    net = resnet18(weights=weights)
    if cfg.freeze_backbone:
        for p in net.parameters():
            p.requires_grad = False
    net.fc = nn.Linear(net.fc.in_features, 1)
    return net


class ResNetDetector:
    def __init__(self, cfg: ResNetConfig, device: str = "cpu"):
        self.cfg, self.device = cfg, device
        self.net = None

    def build(self):
        import torch

        self.net = build_resnet18(self.cfg).to(self.device)
        _ = torch
        return self

    def predict_proba(self, X: np.ndarray, batch_size: int = 32) -> np.ndarray:
        """X: (n, 3, n_mels, n_frames) -> (n,)"""
        import torch

        self.net.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(X), batch_size):
                xb = torch.from_numpy(X[i:i + batch_size]).to(self.device)
                out.append(torch.sigmoid(self.net(xb)).squeeze(-1).cpu().numpy())
        return np.concatenate(out) if out else np.empty(0, dtype=np.float32)

    def save(self, out_dir: str | Path) -> None:
        import torch

        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        # state_dict, BUKAN pickle seluruh objek model
        torch.save(self.net.state_dict(), d / "model.pt")

    @classmethod
    def load(cls, out_dir: str | Path, cfg: ResNetConfig, device: str = "cpu"):
        import torch

        obj = cls(cfg, device).build()
        obj.net.load_state_dict(torch.load(Path(out_dir) / "model.pt", map_location=device))
        obj.net.eval()
        return obj

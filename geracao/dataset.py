"""
Dataset PyTorch para as fatias pré-processadas + aumentos geométricos de máscara.

Cada item devolve:
    image : FloatTensor [1, S, S] em [-1, 1]
    mask  : FloatTensor [C, S, S] one-hot (C = nº de estruturas, inclui fundo)
    label : LongTensor  []  (índice da classe FIGO)
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, WeightedRandomSampler


def one_hot_mask(mask: torch.Tensor, num_channels: int) -> torch.Tensor:
    """[.., H, W] inteiro -> [.., C, H, W] float."""
    oh = F.one_hot(mask.long(), num_channels)  # [.., H, W, C]
    return oh.movedim(-1, -3).float()


# ---------------------------------------------------------------------------
# Aumento geométrico conjunto (imagem + máscara) — roda em lote, CPU ou GPU
# ---------------------------------------------------------------------------
def random_affine_theta(n, max_rot_deg=10.0, scale=(0.9, 1.1), max_shift=0.05, device="cpu"):
    ang = (torch.rand(n, device=device) * 2 - 1) * math.radians(max_rot_deg)
    s = torch.empty(n, device=device).uniform_(*scale)
    tx = (torch.rand(n, device=device) * 2 - 1) * max_shift * 2  # coords normalizadas [-1,1]
    ty = (torch.rand(n, device=device) * 2 - 1) * max_shift * 2
    cos, sin = torch.cos(ang) / s, torch.sin(ang) / s
    theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
    return theta  # [n, 2, 3]


def elastic_offsets(n, size, grid=6, magnitude=0.03, device="cpu"):
    """Campo de deslocamento suave: ruído numa grade grossa, interpolado (bicúbico)."""
    coarse = torch.randn(n, 2, grid, grid, device=device) * magnitude
    return F.interpolate(coarse, size=(size, size), mode="bicubic", align_corners=True).permute(0, 2, 3, 1)


def geometric_augment(image=None, mask_oh=None, elastic=False, **affine_kw):
    """Aplica a MESMA deformação aleatória à imagem e à máscara one-hot.

    image  : [N,1,H,W] em [-1,1] ou None
    mask_oh: [N,C,H,W] one-hot ou None
    """
    ref = image if image is not None else mask_oh
    n, _, h, w = ref.shape
    theta = random_affine_theta(n, device=ref.device, **affine_kw)
    grid = F.affine_grid(theta, (n, 1, h, w), align_corners=False)
    if elastic:
        grid = grid + elastic_offsets(n, h, device=ref.device)
    out_img = out_msk = None
    if image is not None:
        # +1 para que o preenchimento com zero corresponda ao "preto" (-1)
        out_img = F.grid_sample(image + 1, grid, mode="bilinear", padding_mode="zeros",
                                align_corners=False) - 1
    if mask_oh is not None:
        m = F.grid_sample(mask_oh, grid, mode="nearest", padding_mode="zeros", align_corners=False)
        empty = m.sum(1, keepdim=True) == 0
        m[:, :1] = torch.where(empty, torch.ones_like(m[:, :1]), m[:, :1])  # fora da imagem = fundo
        out_msk = m
    return out_img, out_msk


# ---------------------------------------------------------------------------
class UMDSlices(Dataset):
    def __init__(self, data_dir, split="train", manifest="metadata.csv"):
        self.data_dir = Path(data_dir)
        info = json.loads((self.data_dir / "classes.json").read_text())
        self.classes = info["classes"]
        self.num_mask_channels = info["num_mask_channels"]
        self.image_size = info["image_size"]
        df = pd.read_csv(self.data_dir / manifest, dtype={"patient_id": str})
        if split is not None:
            df = df[df["split"] == split]
        self.df = df.reset_index(drop=True)
        self.labels = self.df["label_idx"].to_numpy()

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        d = np.load(self.data_dir / r["path"])
        image = torch.from_numpy(d["image"].astype(np.float32))[None]
        mask = one_hot_mask(torch.from_numpy(d["mask"].astype(np.int64)), self.num_mask_channels)
        return image, mask, torch.tensor(int(r["label_idx"]))


def balanced_sampler(labels: np.ndarray, num_samples: int | None = None) -> WeightedRandomSampler:
    """Amostrador com peso inverso à frequência da classe (todas as classes vistas igualmente)."""
    counts = np.bincount(labels)
    w = 1.0 / counts[labels]
    return WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double),
                                 num_samples=num_samples or len(labels), replacement=True)

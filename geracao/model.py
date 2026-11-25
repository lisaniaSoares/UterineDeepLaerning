"""
U-Net condicional para difusão (estilo DDPM / "improved DDPM").

Condicionamento:
  * MÁSCARA anatômica (one-hot, C canais) -> concatenada à imagem ruidosa na entrada
    (condicionamento espacial, como em SPADE/"semantic diffusion" simplificado).
  * CLASSE FIGO (inteiro)                  -> embedding somado ao embedding do passo t,
    injetado em cada bloco residual via FiLM (escala e deslocamento por canal).
  * Índice extra `num_classes` = token "nulo" (sem classe), usado no classifier-free guidance.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def norm(ch):
    return nn.GroupNorm(32 if ch % 32 == 0 else 8, ch)


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        args = t.float()[:, None] * freqs[None]
        return torch.cat([args.sin(), args.cos()], dim=1)


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, emb_dim, dropout=0.1):
        super().__init__()
        self.norm1, self.conv1 = norm(in_ch), nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.emb = nn.Linear(emb_dim, 2 * out_ch)  # FiLM: (escala, deslocamento)
        self.norm2, self.conv2 = norm(out_ch), nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        nn.init.zeros_(self.conv2.weight)  # bloco começa como identidade -> treino estável
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.emb(F.silu(emb))[:, :, None, None].chunk(2, dim=1)
        h = self.norm2(h) * (1 + scale) + shift
        h = self.conv2(self.drop(F.silu(h)))
        return h + self.skip(x)


class AttnBlock(nn.Module):
    def __init__(self, ch, heads=4):
        super().__init__()
        self.heads = heads
        self.norm = norm(ch)
        self.qkv = nn.Conv2d(ch, 3 * ch, 1)
        self.proj = nn.Conv2d(ch, ch, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x, emb=None):
        b, c, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, 3, self.heads, c // self.heads, h * w).unbind(1)
        q, k, v = (t.transpose(-1, -2) for t in (q, k, v))  # [b, heads, hw, d]
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(-1, -2).reshape(b, c, h, w)
        return x + self.proj(out)


class Downsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, stride=2, padding=1)

    def forward(self, x, emb=None):
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x, emb=None):
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


class EmbSequential(nn.Sequential):
    def forward(self, x, emb):
        for layer in self:
            x = layer(x, emb)
        return x


class ConditionalUNet(nn.Module):
    def __init__(self, num_classes: int, img_channels=1, cond_channels=5, base_ch=64,
                 ch_mult=(1, 2, 4, 4), num_res_blocks=2, attn_resolutions=(32, 16),
                 image_size=128, dropout=0.1):
        super().__init__()
        self.num_classes = num_classes
        self.null_class = num_classes
        self.cond_channels = cond_channels
        emb_dim = base_ch * 4

        self.time_emb = nn.Sequential(SinusoidalTimeEmbedding(base_ch), nn.Linear(base_ch, emb_dim),
                                      nn.SiLU(), nn.Linear(emb_dim, emb_dim))
        self.class_emb = nn.Embedding(num_classes + 1, emb_dim)  # +1 = token nulo

        self.input_conv = nn.Conv2d(img_channels + cond_channels, base_ch, 3, padding=1)

        chans, cur, res = [base_ch], base_ch, image_size
        self.down = nn.ModuleList()
        for level, mult in enumerate(ch_mult):
            out = base_ch * mult
            for _ in range(num_res_blocks):
                layers = [ResBlock(cur, out, emb_dim, dropout)]
                cur = out
                if res in attn_resolutions:
                    layers.append(AttnBlock(cur))
                self.down.append(EmbSequential(*layers))
                chans.append(cur)
            if level != len(ch_mult) - 1:
                self.down.append(EmbSequential(Downsample(cur)))
                chans.append(cur)
                res //= 2

        self.mid = EmbSequential(ResBlock(cur, cur, emb_dim, dropout), AttnBlock(cur),
                                 ResBlock(cur, cur, emb_dim, dropout))

        self.up = nn.ModuleList()
        for level, mult in reversed(list(enumerate(ch_mult))):
            out = base_ch * mult
            for i in range(num_res_blocks + 1):
                layers = [ResBlock(cur + chans.pop(), out, emb_dim, dropout)]
                cur = out
                if res in attn_resolutions:
                    layers.append(AttnBlock(cur))
                if level != 0 and i == num_res_blocks:
                    layers.append(Upsample(cur))
                    res *= 2
                self.up.append(EmbSequential(*layers))

        self.out = nn.Sequential(norm(cur), nn.SiLU(), nn.Conv2d(cur, img_channels, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, x_t, t, mask, y):
        """x_t: [B,1,H,W]  t: [B]  mask: [B,C,H,W]  y: [B] (null_class = sem classe)."""
        emb = self.time_emb(t) + self.class_emb(y)
        h = self.input_conv(torch.cat([x_t, mask], dim=1))
        hs = [h]
        for m in self.down:
            h = m(h, emb)
            hs.append(h)
        h = self.mid(h, emb)
        for m in self.up:
            h = m(torch.cat([h, hs.pop()], dim=1), emb)
        return self.out(h)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

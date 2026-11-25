"""
Processo de difusão gaussiana (DDPM, Ho et al. 2020) com:
  * agenda de ruído cosseno (Nichol & Dhariwal 2021);
  * objetivo de prever o ruído epsilon (perda MSE);
  * dropout de condição para classifier-free guidance (Ho & Salimans 2022);
  * amostragem DDIM (Song et al. 2021), determinística com eta=0, bem mais rápida
    que os 1000 passos do DDPM ancestral.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def cosine_betas(T: int, s: float = 0.008) -> torch.Tensor:
    steps = torch.arange(T + 1, dtype=torch.float64) / T
    f = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2
    alphas_bar = f / f[0]
    betas = 1 - alphas_bar[1:] / alphas_bar[:-1]
    return betas.clamp(max=0.999).float()


def linear_betas(T: int) -> torch.Tensor:
    scale = 1000 / T
    return torch.linspace(scale * 1e-4, scale * 0.02, T)


class GaussianDiffusion:
    def __init__(self, T: int = 1000, schedule: str = "cosine", device="cpu"):
        self.T = T
        betas = cosine_betas(T) if schedule == "cosine" else linear_betas(T)
        self.alphas_bar = torch.cumprod(1 - betas, dim=0).to(device)  # \bar{alpha}_t

    def to(self, device):
        self.alphas_bar = self.alphas_bar.to(device)
        return self

    def _ab(self, t):
        return self.alphas_bar[t].view(-1, 1, 1, 1)

    # ------------------------------------------------------------------ treino
    def q_sample(self, x0, t, noise):
        """x_t = sqrt(ab_t) x0 + sqrt(1 - ab_t) eps   (processo direto, forma fechada)."""
        ab = self._ab(t)
        return ab.sqrt() * x0 + (1 - ab).sqrt() * noise

    def training_loss(self, model, x0, mask, y, p_drop_class=0.15, p_drop_mask=0.1):
        b = x0.shape[0]
        t = torch.randint(0, self.T, (b,), device=x0.device)
        noise = torch.randn_like(x0)
        x_t = self.q_sample(x0, t, noise)
        # dropout de condições -> o mesmo modelo aprende p(x | m, y), p(x | m) e p(x)
        drop_y = torch.rand(b, device=x0.device) < p_drop_class
        y = torch.where(drop_y, torch.full_like(y, model.null_class), y)
        drop_m = (torch.rand(b, device=x0.device) < p_drop_mask).view(-1, 1, 1, 1)
        mask = torch.where(drop_m, torch.zeros_like(mask), mask)
        pred = model(x_t, t, mask, y)
        return F.mse_loss(pred.float(), noise.float())

    # --------------------------------------------------------------- amostragem
    def guided_eps(self, model, x, t, mask, y, guidance, mode="class"):
        """eps_guiado = eps_incond + w (eps_cond - eps_incond).

        mode='class': o ramo "incondicional" mantém a máscara e só remove a classe FIGO
                      -> a guidance reforça especificamente a informação FIGO.
        mode='all'  : remove classe e máscara no ramo incondicional.
        """
        tt = torch.full((x.shape[0],), int(t), device=x.device, dtype=torch.long)
        if guidance == 1.0:
            return model(x, tt, mask, y)
        y_null = torch.full_like(y, model.null_class)
        m_null = mask if mode == "class" else torch.zeros_like(mask)
        eps = model(torch.cat([x, x]), torch.cat([tt, tt]), torch.cat([mask, m_null]),
                    torch.cat([y, y_null]))
        e_c, e_u = eps.chunk(2)
        return e_u + guidance * (e_c - e_u)

    @torch.no_grad()
    def ddim_sample(self, model, mask, y, steps=100, guidance=2.0, eta=0.0, mode="class",
                    generator=None, return_trajectory=False, t_start=None):
        """t_start < T-1 evita os últimos níveis da agenda cosseno, onde o sinal é ~0
        (alpha_bar ~ 1e-9) e qualquer erro de previsão é amplificado milhares de vezes."""
        b, _, h, w = mask.shape
        x = torch.randn(b, 1, h, w, device=mask.device, generator=generator)
        t0 = self.T - 1 if t_start is None else int(t_start)
        ts = torch.linspace(t0, 0, steps, device=mask.device).round().long()
        traj = []
        for i, t in enumerate(ts):
            ab_t = self.alphas_bar[t]
            ab_prev = self.alphas_bar[ts[i + 1]] if i + 1 < len(ts) else torch.tensor(1.0, device=x.device)
            eps = self.guided_eps(model, x, t, mask, y, guidance, mode).float()
            x0 = ((x - (1 - ab_t).sqrt() * eps) / ab_t.sqrt()).clamp(-1, 1)
            eps = (x - ab_t.sqrt() * x0) / (1 - ab_t).sqrt()  # coerente com o x0 recortado
            sigma = eta * ((1 - ab_prev) / (1 - ab_t) * (1 - ab_t / ab_prev)).sqrt()
            noise = torch.randn(x.shape, device=x.device, generator=generator) if eta > 0 else 0.0
            x = ab_prev.sqrt() * x0 + (1 - ab_prev - sigma ** 2).clamp(min=0).sqrt() * eps + sigma * noise
            if return_trajectory and i % max(1, steps // 8) == 0:
                traj.append(x0.cpu())
        return (x, traj) if return_trajectory else x

"""
Compara configurações de AMOSTRAGEM do mesmo checkpoint, com o MESMO ruído inicial,
nas mesmas máscaras de validação (pacientes que a difusão não viu).

Para cada configuração, imprime:
  - sat%  : fração de pixels saturados (|x| > 0,98) -> mede o "estouro" de contraste;
  - média e desvio de intensidade, comparados com os das imagens reais.
E salva uma figura com uma linha por configuração.

Uso (Colab, com GPU):
    python sweep_sampling.py --data_dir /content/data_umd --ckpt RUNS/last.pt --out sweep.png
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from dataset import UMDSlices
from generate import load_model

CONFIGS = [
    # (rótulo, pesos EMA?, modo, guidance, t_start, passos)
    ("EMA  all w=1.0 t0=999 50p", True, "all", 1.0, None, 50),
    ("EMA  all w=1.5 t0=999 50p", True, "all", 1.5, None, 50),
    ("EMA  all w=2.0 t0=999 50p", True, "all", 2.0, None, 50),
    ("EMA  class w=2.0 t0=999 50p", True, "class", 2.0, None, 50),
    ("EMA  all w=1.0 t0=980 50p", True, "all", 1.0, 980, 50),
    ("EMA  all w=1.5 t0=980 50p", True, "all", 1.5, 980, 50),
    ("EMA  all w=1.5 t0=980 100p", True, "all", 1.5, 980, 100),
    ("CRU  all w=1.5 t0=980 50p", False, "all", 1.5, 980, 50),
]


def stats(x):
    x = x.float().cpu().numpy()
    return 100 * (np.abs(x) > 0.98).mean(), x.mean(), x.std()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="sweep.png")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    val = UMDSlices(args.data_dir, "val")
    com_mioma = val.df.index[val.df["myoma_px"] > 0].to_numpy()
    idx = com_mioma[np.linspace(0, len(com_mioma) - 1, args.n).astype(int)]
    x, m, _ = map(torch.stack, zip(*[val[int(i)] for i in idx]))
    x, m = x.to(dev), m.to(dev)
    y = torch.zeros(len(x), dtype=torch.long, device=dev)

    s, mu, sd = stats(x)
    print(f"{'REAIS':32s} sat={s:5.1f}%  média={mu:+.3f}  dp={sd:.3f}")
    rows, labels = [x.cpu()], ["real"]
    models = {}
    for label, ema, mode, w, t0, steps in CONFIGS:
        if ema not in models:
            models[ema] = load_model(args.ckpt, dev, use_ema=ema)[:2]
        model, diff = models[ema]
        g = torch.Generator(device=dev).manual_seed(args.seed)  # mesmo ruído para todas
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
            out = diff.ddim_sample(model, m, y, steps=steps, guidance=w, mode=mode,
                                   generator=g, t_start=t0).float().clamp(-1, 1)
        s, mu, sd = stats(out)
        print(f"{label:32s} sat={s:5.1f}%  média={mu:+.3f}  dp={sd:.3f}")
        rows.append(out.cpu()); labels.append(label)

    mask_vis = (m.argmax(1).float().cpu() / (m.shape[1] - 1))
    n = len(x)
    fig, axes = plt.subplots(len(rows) + 1, n, figsize=(1.6 * n, 1.6 * (len(rows) + 1)))
    for j in range(n):
        axes[0, j].imshow(mask_vis[j], cmap="gray", vmin=0, vmax=1)
        for r, row in enumerate(rows, start=1):
            axes[r, j].imshow(row[j, 0], cmap="gray", vmin=-1, vmax=1)
    for r, lab in enumerate(["máscara"] + labels):
        axes[r, 0].set_ylabel(lab, fontsize=6, rotation=0, ha="right", va="center")
    for a in axes.ravel():
        a.set_xticks([]); a.set_yticks([])
    fig.tight_layout()
    fig.savefig(args.out, dpi=110)
    print("figura salva em", args.out)


if __name__ == "__main__":
    main()

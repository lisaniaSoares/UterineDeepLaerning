"""
ETAPA 3b — Avaliação (e filtragem) das imagens sintéticas.

Modo A — `--ckpt` (fidelidade em anatomias NÃO vistas no treino da difusão):
    gera imagens a partir das máscaras + classes do split de VALIDAÇÃO e compara com as
    imagens reais correspondentes:
      * FID e KID (geradas vs reais de val), global e por classe;
      * LPIPS pareado  (gerada vs real com a MESMA máscara; menor = mais fiel);
      * LPIPS diversidade (duas gerações da mesma máscara; maior = mais diverso).
    Essas imagens servem SÓ para avaliação; não use no treino do classificador.

Modo B — `--synth_dir` (o conjunto que vai para o classificador):
      * FID/KID do pool sintético vs reais de treino, global e por classe;
      * verificação de memorização: similaridade com o vizinho mais próximo do treino
        (cosseno em features Inception e em pixels). Amostras acima do limiar são marcadas
        e removidas dos manifestos `synthetic_rXXX.csv` se `--drop_memorized`.

Observação: FID/KID usam a Inception-v3 do torchvision (ImageNet). Os valores são
comparáveis ENTRE os seus experimentos, não com números absolutos de outros artigos.

Exemplos:
    python evaluate_generation.py --data_dir data_umd --ckpt runs/ddpm128/last.pt --out eval_val
    python evaluate_generation.py --data_dir data_umd --synth_dir synth --out eval_pool --drop_memorized
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import linalg
from torch.utils.data import DataLoader

from dataset import UMDSlices


# ---------------------------------------------------------------------------
# Extrator de features (Inception-v3, camada de pooling 2048-d)
# ---------------------------------------------------------------------------
class InceptionFeatures(torch.nn.Module):
    def __init__(self):
        super().__init__()
        from torchvision.models import Inception_V3_Weights, inception_v3
        net = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1)
        net.fc = torch.nn.Identity()
        self.net = net.eval().requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    @torch.no_grad()
    def forward(self, x):  # x: [B,1,H,W] em [-1,1]
        x = ((x + 1) / 2).clamp(0, 1).repeat(1, 3, 1, 1)
        x = F.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False)
        return self.net((x - self.mean) / self.std)


def fid_from_feats(f1: np.ndarray, f2: np.ndarray) -> float:
    mu1, mu2 = f1.mean(0), f2.mean(0)
    s1, s2 = np.cov(f1, rowvar=False), np.cov(f2, rowvar=False)
    covmean, _ = linalg.sqrtm(s1 @ s2, disp=False)
    if not np.isfinite(covmean).all():
        eps = np.eye(s1.shape[0]) * 1e-6
        covmean = linalg.sqrtm((s1 + eps) @ (s2 + eps))
    covmean = covmean.real
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * covmean))


def kid_from_feats(f1, f2, n_subsets=50, subset_size=500, seed=0):
    """KID (Bińkowski et al. 2018): MMD^2 não-enviesado com kernel polinomial cúbico.
    Menos enviesado que o FID para poucos exemplos (o nosso caso)."""
    rng = np.random.default_rng(seed)
    d = f1.shape[1]
    m = min(subset_size, len(f1), len(f2))
    vals = []
    for _ in range(n_subsets):
        x = f1[rng.choice(len(f1), m, replace=False)]
        y = f2[rng.choice(len(f2), m, replace=False)]
        kxx = (x @ x.T / d + 1) ** 3
        kyy = (y @ y.T / d + 1) ** 3
        kxy = (x @ y.T / d + 1) ** 3
        vals.append((kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
                    - 2 * kxy.mean())
    return float(np.mean(vals)), float(np.std(vals))


@torch.no_grad()
def extract(feat_net, loader, device):
    feats, imgs, labels = [], [], []
    for x, _, y in loader:
        feats.append(feat_net(x.to(device)).cpu().numpy())
        imgs.append(F.interpolate(x, size=(64, 64), mode="area").flatten(1))
        labels.append(y.numpy())
    return np.concatenate(feats), torch.cat(imgs), np.concatenate(labels)


def dist_metrics(f_real, y_real, f_gen, y_gen, classes):
    res = {"global": {"FID": fid_from_feats(f_real, f_gen), "KID": kid_from_feats(f_real, f_gen),
                      "n_real": len(f_real), "n_gen": len(f_gen)}}
    for c, name in enumerate(classes):
        a, b = f_real[y_real == c], f_gen[y_gen == c]
        if len(a) >= 10 and len(b) >= 10:
            res[name] = {"FID": fid_from_feats(a, b), "KID": kid_from_feats(a, b, subset_size=min(len(a), len(b), 200)),
                         "n_real": len(a), "n_gen": len(b)}
    return res


def get_lpips(device):
    try:
        import lpips
    except ImportError:
        print("AVISO: pacote 'lpips' não instalado (pip install lpips) — LPIPS será pulado.")
        return None
    return lpips.LPIPS(net="alex", verbose=False).to(device).eval()


def lp(lpips_net, a, b):
    return lpips_net(a.repeat(1, 3, 1, 1), b.repeat(1, 3, 1, 1)).flatten()


# ---------------------------------------------------------------------------
def mode_ckpt(args, device, feat_net):
    from generate import load_model

    model, diffusion, ck = load_model(args.ckpt, device, use_ema=not args.no_ema)
    val = UMDSlices(args.data_dir, "val")
    if args.max_samples:
        val.df = val.df.sample(min(args.max_samples, len(val.df)), random_state=0).reset_index(drop=True)
        val.labels = val.df["label_idx"].to_numpy()
    dl = DataLoader(val, batch_size=args.batch_size, shuffle=False, num_workers=2)
    lpips_net = get_lpips(device)
    g = torch.Generator(device=device).manual_seed(0)
    f_real, f_gen, ys, pair, div, examples = [], [], [], [], [], []
    for x, m, y in dl:
        x, m, y = x.to(device), m.to(device), y.to(device)
        y_in = torch.zeros_like(y) if ck.get("mask_only") else y
        mode = args.guidance_mode or ("all" if ck.get("mask_only") else "class")
        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            g1 = diffusion.ddim_sample(model, m, y_in, steps=args.steps, guidance=args.guidance, mode=mode, generator=g, t_start=args.t_start, eta=args.eta).float()
            g2 = diffusion.ddim_sample(model, m, y_in, steps=args.steps, guidance=args.guidance, mode=mode, generator=g, t_start=args.t_start, eta=args.eta).float()
            if args.save_examples and not examples:
                k = min(8, x.shape[0])
                mvis = (m[:k].argmax(1, keepdim=True).float() / (m.shape[1] - 1)) * 2 - 1
                examples.append((torch.cat([mvis, x[:k], g1[:k], g2[:k]]).cpu(), k))
        f_real.append(feat_net(x).cpu().numpy()); f_gen.append(feat_net(g1).cpu().numpy())
        ys.append(y.cpu().numpy())
        if lpips_net is not None:
            with torch.no_grad():
                pair.append(lp(lpips_net, g1, x).cpu()); div.append(lp(lpips_net, g1, g2).cpu())
    f_real, f_gen, ys = map(np.concatenate, (f_real, f_gen, ys))
    res = dist_metrics(f_real, ys, f_gen, ys, val.classes)
    if pair:
        pair, div = torch.cat(pair).numpy(), torch.cat(div).numpy()
        res["LPIPS_pareado_media"], res["LPIPS_pareado_dp"] = float(pair.mean()), float(pair.std())
        res["LPIPS_diversidade_media"], res["LPIPS_diversidade_dp"] = float(div.mean()), float(div.std())
        for c, name in enumerate(val.classes):
            if (ys == c).any():
                res.setdefault(name, {})["LPIPS_pareado"] = float(pair[ys == c].mean())
                res[name]["LPIPS_diversidade"] = float(div[ys == c].mean())
    if examples:
        from torchvision.utils import save_image
        grid, k = examples[0]  # linhas: máscara / real / gerada 1 / gerada 2
        save_image((grid.clamp(-1, 1) + 1) / 2, Path(args.out) / "exemplos_val.png", nrow=k)
    res["ckpt_step"] = ck.get("step"); res["guidance"] = args.guidance; res["steps"] = args.steps
    return res


def mode_synth(args, device, feat_net):
    synth_dir = Path(args.synth_dir)
    train = UMDSlices(args.data_dir, "train")
    pool = UMDSlices(args.data_dir, split=None, manifest=str((synth_dir / "synthetic_pool.csv").resolve()))
    if args.max_samples and len(pool) > args.max_samples:
        keep = pool.df.sample(args.max_samples, random_state=0).index
        pool.df = pool.df.loc[keep].reset_index(drop=True); pool.labels = pool.df["label_idx"].to_numpy()
    kw = dict(batch_size=args.batch_size, shuffle=False, num_workers=2)
    f_tr, px_tr, y_tr = extract(feat_net, DataLoader(train, **kw), device)
    f_sy, px_sy, y_sy = extract(feat_net, DataLoader(pool, **kw), device)
    res = dist_metrics(f_tr, y_tr, f_sy, y_sy, train.classes)

    # --- memorização: vizinho mais próximo no treino
    def nn_sim(a, b):
        a = F.normalize(torch.as_tensor(a, dtype=torch.float32, device=device), dim=1)
        b = F.normalize(torch.as_tensor(b, dtype=torch.float32, device=device), dim=1)
        sims = [(a[i:i + 512] @ b.T).max(1) for i in range(0, len(a), 512)]
        return torch.cat([s.values for s in sims]).cpu().numpy(), torch.cat([s.indices for s in sims]).cpu().numpy()

    feat_sim, feat_idx = nn_sim(f_sy, f_tr)
    pix_sim, _ = nn_sim(px_sy - px_sy.mean(1, keepdim=True), px_tr - px_tr.mean(1, keepdim=True))
    rep = pool.df[["path", "figo_class", "source_patient"]].copy()
    rep["nn_feat_sim"], rep["nn_pixel_corr"] = feat_sim, pix_sim
    rep["nn_train_path"] = train.df["path"].to_numpy()[feat_idx]
    rep["memorized"] = (feat_sim > args.feat_thr) | (pix_sim > args.pix_thr)
    rep.to_csv(Path(args.out) / "memorization_report.csv", index=False)
    res["memorizacao"] = {"limiar_feat": args.feat_thr, "limiar_pixel": args.pix_thr,
                          "n_marcadas": int(rep["memorized"].sum()), "n_total": len(rep),
                          "feat_sim_p50_p95_max": np.percentile(feat_sim, [50, 95, 100]).round(4).tolist(),
                          "pixel_corr_p50_p95_max": np.percentile(pix_sim, [50, 95, 100]).round(4).tolist()}
    if args.drop_memorized and rep["memorized"].any():
        bad = set(rep.loc[rep["memorized"], "path"])
        for f in synth_dir.glob("synthetic_r*.csv"):
            d = pd.read_csv(f)
            d[~d["path"].isin(bad)].to_csv(f, index=False)
        print(f"{len(bad)} amostras removidas dos manifestos synthetic_r*.csv")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_dir", default="data_umd")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--synth_dir", default=None)
    ap.add_argument("--out", default="eval")
    ap.add_argument("--guidance", type=float, default=2.0)
    ap.add_argument("--guidance_mode", choices=["class", "all"], default=None)
    ap.add_argument("--t_start", type=int, default=None)
    ap.add_argument("--eta", type=float, default=0.0, help="0 = DDIM determinístico; 1 = estocástico (tipo DDPM)")
    ap.add_argument("--no_ema", action="store_true", help="usa os pesos crus em vez dos EMA")
    ap.add_argument("--save_examples", action="store_true", help="salva grade máscara/real/gerada/gerada")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_samples", type=int, default=None)
    ap.add_argument("--feat_thr", type=float, default=0.95)
    ap.add_argument("--pix_thr", type=float, default=0.95)
    ap.add_argument("--drop_memorized", action="store_true")
    args = ap.parse_args()
    if not args.ckpt and not args.synth_dir:
        ap.error("use --ckpt (modo A) e/ou --synth_dir (modo B)")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    Path(args.out).mkdir(parents=True, exist_ok=True)
    feat_net = InceptionFeatures().to(device)
    results = {}
    if args.ckpt:
        results["A_fidelidade_val"] = mode_ckpt(args, device, feat_net)
    if args.synth_dir:
        results["B_pool_sintetico"] = mode_synth(args, device, feat_net)
    txt = json.dumps(results, indent=2, ensure_ascii=False)
    (Path(args.out) / "metrics.json").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()

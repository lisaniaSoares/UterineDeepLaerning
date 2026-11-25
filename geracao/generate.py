"""
ETAPA 3a — Geração do conjunto sintético condicionado (máscara + FIGO).

Para cada imagem sintética:
  1. sorteia uma fatia REAL do split de treino da classe desejada (nunca val/teste);
  2. pega a máscara dessa fatia e, opcionalmente, deforma-a (afim + elástica leve)
     para criar novas configurações anatômicas;
  3. gera a imagem com DDIM + classifier-free guidance, condicionada à máscara e à classe.

Gera UM único "pool" com o tamanho da maior proporção pedida e escreve um manifesto por
proporção (subconjuntos ANINHADOS: 25% ⊂ 50% ⊂ 100% ⊂ 200%). O formato dos manifestos é o
mesmo do metadata.csv, então o classificador da dupla só precisa concatenar:

    real_train = metadata.csv[split == 'train']
    treino_hibrido = concat(real_train, synth_dir/synthetic_r050.csv)

Exemplo:
    python generate.py --ckpt runs/ddpm128/last.pt --data_dir data_umd --out_dir synth \
        --ratios 0.25 0.5 1 2 --strategy balanced --guidance 2.0 --steps 100
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torchvision.utils import save_image

import common
import config
from dataset import UMDSlices, geometric_augment
from diffusion import GaussianDiffusion
from train_diffusion import build_model


def load_model(ckpt_path, device, use_ema=True):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_model(ck["model_cfg"]).to(device).eval()
    model.load_state_dict(ck["ema" if use_ema else "model"])
    diffusion = GaussianDiffusion(ck["T"], ck["schedule"], device)
    return model, diffusion, ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data_dir", default="data_umd")
    ap.add_argument("--out_dir", default="synth")
    ap.add_argument("--ratios", type=float, nargs="+", default=[0.25, 0.5, 1.0, 2.0],
                    help="nº de sintéticas como fração do nº de fatias reais de treino")
    ap.add_argument("--strategy", choices=["proportional", "balanced"], default="balanced")
    ap.add_argument("--guidance", type=float, default=2.0)
    ap.add_argument("--guidance_mode", choices=["class", "all"], default=None,
                    help="padrão: 'all' se o modelo é --mask_only, senão 'class'")
    ap.add_argument("--exclude_classes", nargs="*", default=["sem_mioma"],
                    help="classes que NÃO recebem sintéticas (padrão: fatias sem mioma)")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--eta", type=float, default=0.0)
    ap.add_argument("--t_start", type=int, default=None, help="passo inicial da amostragem (padrão T-1)")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--no_mask_aug", action="store_true", help="usa as máscaras reais sem deformar")
    ap.add_argument("--elastic", action="store_true", help="inclui deformação elástica na máscara")
    ap.add_argument("--no_ema", action="store_true")
    ap.add_argument("--save_png", action="store_true", help="salva também PNGs individuais")
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model, diffusion, ck = load_model(args.ckpt, device, use_ema=not args.no_ema)

    train = UMDSlices(args.data_dir, "train")
    classes = train.classes
    assert classes == ck["classes"], "classes do checkpoint diferentes das do data_dir!"
    mask_only = bool(ck.get("mask_only", False))
    if args.guidance_mode is None:
        args.guidance_mode = "all" if mask_only else "class"
    real_counts = train.df.loc[~train.df["figo_class"].isin(args.exclude_classes), "figo_class"].value_counts().to_dict()
    n_real = len(train)  # orçamento relativo a TODAS as fatias reais de treino
    budgets = {r: int(math.ceil(r * n_real)) for r in args.ratios}
    alloc = {r: common.allocate_counts(real_counts, b, args.strategy) for r, b in budgets.items()}
    r_max = max(args.ratios)
    pool_counts = alloc[r_max]
    print(f"fatias reais de treino: {n_real} -> {real_counts}")
    for r in sorted(args.ratios):
        print(f"  proporção {r:>4}: {budgets[r]} sintéticas -> {alloc[r]}")

    out = Path(args.out_dir)
    (out / "slices").mkdir(parents=True, exist_ok=True)
    if args.save_png:
        (out / "png").mkdir(exist_ok=True)

    rows = []
    for cls in classes:
        n = pool_counts.get(cls, 0)
        if n == 0:
            continue
        c_idx = classes.index(cls)
        src_idx = train.df.index[train.df["figo_class"] == cls].to_numpy()
        # percorre as fatias da classe em ordem aleatória, repetindo se precisar (cíclico)
        order = np.concatenate([rng.permutation(src_idx) for _ in range(math.ceil(n / len(src_idx)))])[:n]
        print(f"gerando {n} imagens da classe {cls} ...")
        for b0 in range(0, n, args.batch_size):
            ids = order[b0:b0 + args.batch_size]
            _, masks, _ = zip(*[train[int(i)] for i in ids])
            m = torch.stack(masks).to(device)
            if not args.no_mask_aug:
                _, m = geometric_augment(None, m, elastic=args.elastic)
            y = torch.full((len(ids),), 0 if mask_only else c_idx, device=device, dtype=torch.long)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                x = diffusion.ddim_sample(model, m, y, steps=args.steps, guidance=args.guidance,
                                          eta=args.eta, mode=args.guidance_mode, t_start=args.t_start)
            x = x.float().clamp(-1, 1).cpu()
            m_int = m.argmax(1).to(torch.uint8).cpu()
            for j, i in enumerate(ids):
                k = b0 + j
                src = train.df.loc[int(i)]
                rel = f"slices/{cls}_{k:05d}.npz"
                np.savez_compressed(out / rel, image=x[j, 0].numpy().astype(np.float16),
                                    mask=m_int[j].numpy())
                if args.save_png:
                    save_image((x[j] + 1) / 2, out / "png" / f"{cls}_{k:05d}.png")
                rows.append(dict(path=str(Path(args.out_dir).resolve() / rel), patient_id=f"synth_{src['patient_id']}",
                                 slice_idx=-1, figo_raw="", figo_class=cls, label_idx=c_idx,
                                 myoma_px=int((m_int[j] == config.MYOMA_CHANNEL).sum()), source="synthetic", split="train",
                                 source_patient=src["patient_id"], source_path=src["path"],
                                 mask_augmented=not args.no_mask_aug, order_in_class=k))

    pool = pd.DataFrame(rows)
    pool.to_csv(out / "synthetic_pool.csv", index=False)
    for r in args.ratios:
        parts = [pool[(pool["figo_class"] == c) & (pool["order_in_class"] < min(alloc[r].get(c, 0), pool_counts.get(c, 0)))]
                 for c in classes]
        sub = pd.concat(parts)
        sub.to_csv(out / f"synthetic_r{int(round(r * 100)):03d}.csv", index=False)
        print(f"manifesto {r:>4}: {len(sub)} imagens")
    (out / "generation_config.json").write_text(json.dumps(
        dict(args=vars(args), ckpt_step=ck.get("step"), classes=classes, real_counts=real_counts,
             allocation={str(r): a for r, a in alloc.items()}), indent=2, ensure_ascii=False))
    print("Pronto.")


if __name__ == "__main__":
    main()

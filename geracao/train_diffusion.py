"""
ETAPA 2 — Treino do modelo de difusão condicionado (máscara anatômica + classe FIGO).

Usa SOMENTE o split 'train' (o 'val' serve para monitorar a perda e para amostras de
conferência; o 'test' nunca é tocado aqui).

Exemplo (GPU do Colab):
    python train_diffusion.py --data_dir data_umd --out_dir runs/ddpm128 \
        --batch_size 16 --max_steps 60000 --balanced --augment
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from dataset import UMDSlices, balanced_sampler, geometric_augment
from diffusion import GaussianDiffusion
from model import ConditionalUNet, count_params


class EMA:
    """Média móvel exponencial dos pesos — as amostras do modelo EMA são bem melhores."""

    def __init__(self, model, decay=0.9995):
        self.decay = decay
        self.model = copy.deepcopy(model).eval().requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for pe, p in zip(self.model.parameters(), model.parameters()):
            pe.mul_(self.decay).add_(p.detach(), alpha=1 - self.decay)
        for be, b in zip(self.model.buffers(), model.buffers()):
            be.copy_(b)


def infinite(loader):
    while True:
        yield from loader


def build_model(model_cfg):
    return ConditionalUNet(**model_cfg)


@torch.no_grad()
def val_loss(diffusion, model, loader, device, n_batches=20, mask_only=False):
    """Perda de difusão no val com t e ruído fixos (semente) -> curva comparável entre passos."""
    g = torch.Generator(device=device).manual_seed(0)
    tot, n = 0.0, 0
    for i, (x0, m, y) in enumerate(loader):
        if i >= n_batches:
            break
        x0, m, y = x0.to(device), m.to(device), y.to(device)
        if mask_only:
            y = torch.zeros_like(y)
        t = torch.randint(0, diffusion.T, (x0.shape[0],), device=device, generator=g)
        noise = torch.randn(x0.shape, device=device, generator=g)
        pred = model(diffusion.q_sample(x0, t, noise), t, m, y)
        tot += torch.nn.functional.mse_loss(pred.float(), noise).item() * x0.shape[0]
        n += x0.shape[0]
    return tot / max(n, 1)


@torch.no_grad()
def sample_grid(diffusion, model, fixed, path, steps, guidance, raw_model=None):
    """Salva grade: máscaras / reais / geradas com pesos EMA / geradas com pesos crus (se dado)."""
    x_real, m, y = fixed
    rows = [(m.argmax(1, keepdim=True).float() / (m.shape[1] - 1)) * 2 - 1, x_real]
    rows.append(diffusion.ddim_sample(model, m, y, steps=steps, guidance=guidance).clamp(-1, 1))
    if raw_model is not None:
        was_training = raw_model.training
        raw_model.eval()
        rows.append(diffusion.ddim_sample(raw_model, m, y, steps=steps, guidance=guidance).clamp(-1, 1))
        raw_model.train(was_training)
    grid = torch.cat(rows)
    save_image((grid + 1) / 2, path, nrow=x_real.shape[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data_umd")
    ap.add_argument("--out_dir", default="runs/ddpm")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--max_steps", type=int, default=60000)
    ap.add_argument("--ema_decay", type=float, default=0.9995)
    ap.add_argument("--T", type=int, default=1000)
    ap.add_argument("--schedule", choices=["cosine", "linear"], default="cosine")
    ap.add_argument("--p_drop_class", type=float, default=0.15)
    ap.add_argument("--p_drop_mask", type=float, default=0.10)
    ap.add_argument("--mask_only", action="store_true",
                    help="condiciona SÓ na máscara (ignora a classe) — modo para segmentação")
    ap.add_argument("--balanced", action="store_true", help="amostragem balanceada por classe FIGO")
    ap.add_argument("--augment", action="store_true", help="afim leve conjunta imagem+máscara")
    ap.add_argument("--base_ch", type=int, default=64)
    ap.add_argument("--ch_mult", type=int, nargs="+", default=[1, 2, 4, 4])
    ap.add_argument("--num_res_blocks", type=int, default=2)
    ap.add_argument("--attn_res", type=int, nargs="+", default=[32, 16])
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--log_every", type=int, default=100)
    ap.add_argument("--eval_every", type=int, default=2500)
    ap.add_argument("--ckpt_every", type=int, default=5000)
    ap.add_argument("--sample_steps", type=int, default=50)
    ap.add_argument("--guidance", type=float, default=2.0)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--resume", default=None, help="caminho de checkpoint para continuar")
    ap.add_argument("--no_amp", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda" and not args.no_amp
    out = Path(args.out_dir)
    (out / "samples").mkdir(parents=True, exist_ok=True)

    train_ds = UMDSlices(args.data_dir, "train")
    val_ds = UMDSlices(args.data_dir, "val")
    if len(val_ds) == 0:
        val_ds = train_ds
    sampler = balanced_sampler(train_ds.labels) if args.balanced else None
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, shuffle=sampler is None,
                          num_workers=args.num_workers, drop_last=True, pin_memory=True)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    print(f"treino: {len(train_ds)} fatias | val: {len(val_ds)} | classes: {train_ds.classes}")

    model_cfg = dict(num_classes=1 if args.mask_only else len(train_ds.classes), img_channels=1,
                     cond_channels=train_ds.num_mask_channels, base_ch=args.base_ch,
                     ch_mult=tuple(args.ch_mult), num_res_blocks=args.num_res_blocks,
                     attn_resolutions=tuple(args.attn_res), image_size=train_ds.image_size,
                     dropout=args.dropout)
    model = build_model(model_cfg).to(device)
    print(f"parâmetros: {count_params(model) / 1e6:.1f} M")
    ema = EMA(model, args.ema_decay)
    diffusion = GaussianDiffusion(args.T, args.schedule, device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    step = 0
    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); ema.model.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"]); step = ck["step"]
        print(f"retomando do passo {step}")

    # lote fixo para as grades de amostras: 1 fatia de val por classe (até 8)
    fixed_idx = [int(val_ds.df.index[val_ds.df["label_idx"] == c][0])
                 for c in range(len(train_ds.classes)) if (val_ds.df["label_idx"] == c).any()][:8]
    xs, ms, ys = zip(*[val_ds[i] for i in fixed_idx])
    ys = torch.stack(ys)
    if args.mask_only:
        ys = torch.zeros_like(ys)
    fixed = (torch.stack(xs).to(device), torch.stack(ms).to(device), ys.to(device))

    cfg_dump = dict(model_cfg=model_cfg, classes=train_ds.classes, mask_only=args.mask_only,
                    T=args.T, schedule=args.schedule,
                    args=vars(args))
    (out / "config.json").write_text(json.dumps(cfg_dump, indent=2, ensure_ascii=False))
    log_f = open(out / "log.csv", "a", newline="")
    log = csv.writer(log_f)
    if step == 0:
        log.writerow(["step", "train_loss", "val_loss_ema", "lr", "sec"])

    def save_ckpt(name):
        torch.save(dict(model=model.state_dict(), ema=ema.model.state_dict(), opt=opt.state_dict(),
                        sched=sched.state_dict(), scaler=scaler.state_dict(), step=step, **cfg_dump),
                   out / name)

    model.train()
    data = infinite(train_dl)
    t0, run = time.time(), 0.0
    best_val = float("inf")
    while step < args.max_steps:
        x0, m, y = next(data)
        x0, m, y = x0.to(device, non_blocking=True), m.to(device, non_blocking=True), y.to(device)
        if args.mask_only:
            y = torch.zeros_like(y)
        if args.augment and torch.rand(()) < 0.5:
            x0, m = geometric_augment(x0, m)
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            loss = diffusion.training_loss(model, x0, m, y, args.p_drop_class, args.p_drop_mask)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sched.step()
        ema.update(model)
        step += 1
        run += loss.item()

        if step % args.log_every == 0:
            print(f"passo {step:>7d} | perda {run / args.log_every:.4f} | lr {sched.get_last_lr()[0]:.2e} "
                  f"| {time.time() - t0:.0f}s")
            log.writerow([step, run / args.log_every, "", sched.get_last_lr()[0], time.time() - t0])
            log_f.flush()
            run = 0.0
        if step % args.eval_every == 0:
            vl = val_loss(diffusion, ema.model, val_dl, device, mask_only=args.mask_only)
            print(f"  val (EMA) = {vl:.4f}")
            log.writerow([step, "", vl, "", time.time() - t0]); log_f.flush()
            sample_grid(diffusion, ema.model, fixed, out / "samples" / f"step_{step:07d}.png",
                        args.sample_steps, args.guidance, raw_model=model)
            if vl < best_val:
                best_val = vl
                save_ckpt("best.pt")
        if step % args.ckpt_every == 0:
            save_ckpt("last.pt")
    save_ckpt("last.pt")
    print("Treino concluído.")


if __name__ == "__main__":
    main()

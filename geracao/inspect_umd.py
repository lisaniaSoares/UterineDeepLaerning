"""
ETAPA 0 — Inspeção do UMD antes de pré-processar.

Responde às perguntas que o código precisa saber e que dependem do download:
  1. Como as pastas/arquivos estão organizados?
  2. Existe planilha (CSV/XLSX) com o tipo FIGO? Quais colunas?
  3. Os pares imagem/máscara estão sendo encontrados corretamente?
  4. Quais VALORES aparecem nas máscaras (confira config.RAW_MASK_TO_CHANNEL)?
  5. Formas, espaçamento (mm) e orientação dos volumes.

Uso:
    python inspect_umd.py --root /dados/UMD --n 5
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from preprocess import find_nifti_pairs


def print_tree(root: Path, max_depth=3, max_entries=8, prefix="", depth=0):
    if depth > max_depth:
        return
    entries = sorted(root.iterdir(), key=lambda p: (p.is_file(), p.name))
    for i, p in enumerate(entries[:max_entries]):
        print(f"{prefix}{'└── ' if i == len(entries) - 1 else '├── '}{p.name}{'/' if p.is_dir() else ''}")
        if p.is_dir():
            print_tree(p, max_depth, max_entries, prefix + "    ", depth + 1)
    if len(entries) > max_entries:
        print(f"{prefix}    ... (+{len(entries) - max_entries} itens)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--n", type=int, default=5, help="quantos pares abrir")
    ap.add_argument("--id_regex", default=None)
    ap.add_argument("--save_png", default="inspecao_umd.png")
    args = ap.parse_args()
    root = Path(args.root)

    print("=" * 70, "\n1) ESTRUTURA DE PASTAS\n" + "=" * 70)
    print_tree(root)

    print("=" * 70, "\n2) PLANILHAS ENCONTRADAS\n" + "=" * 70)
    import pandas as pd
    tabs = [p for p in root.rglob("*") if p.suffix.lower() in {".csv", ".xlsx", ".xls", ".txt", ".json"}]
    for t in tabs[:10]:
        print(f"--> {t.relative_to(root)}")
        try:
            df = pd.read_excel(t) if t.suffix.lower() in {".xlsx", ".xls"} else pd.read_csv(t)
            print("    colunas:", list(df.columns))
            print(df.head(5).to_string(max_cols=10))
        except Exception as e:  # noqa: BLE001
            print("    (não foi possível ler como tabela:", e, ")")
    if not tabs:
        print("Nenhuma planilha. O tipo FIGO pode estar na máscara (valores extras) "
              "ou no nome das pastas — veja os itens 1 e 4.")

    print("=" * 70, "\n3) PARES IMAGEM/MÁSCARA\n" + "=" * 70)
    pairs, warns = find_nifti_pairs(root, args.id_regex)
    print(f"{len(pairs)} pares. Primeiros:")
    for pid, ip, mp in pairs[:5]:
        print(f"  id={pid}\n     img : {ip.relative_to(root)}\n     mask: {mp.relative_to(root)}")
    for w in warns[:10]:
        print("  AVISO:", w)

    print("=" * 70, "\n4/5) CONTEÚDO DOS VOLUMES\n" + "=" * 70)
    import nibabel as nib
    all_vals = Counter()
    first = None
    for pid, ip, mp in pairs[: args.n]:
        im, mk = nib.load(str(ip)), nib.load(str(mp))
        m = np.rint(np.asarray(mk.dataobj)).astype(int)
        vals, cnts = np.unique(m, return_counts=True)
        all_vals.update(dict(zip(vals.tolist(), cnts.tolist())))
        print(f"[{pid}] forma={im.shape} mm={tuple(round(float(z), 2) for z in im.header.get_zooms()[:3])} "
              f"orient={''.join(nib.aff2axcodes(im.affine))} | valores máscara={dict(zip(vals.tolist(), cnts.tolist()))}")
        if first is None:
            first = (pid, np.asarray(im.dataobj, dtype=np.float32), m)
    print("\nValores somados nas máscaras inspecionadas:", dict(sorted(all_vals.items())))
    print("Compare com config.RAW_MASK_TO_CHANNEL. Mais de 5 valores distintos pode indicar\n"
          "que o tipo FIGO está codificado na máscara (use config.FIGO_MASK_VALUES).")

    if first is not None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        pid, vol, m = first
        ax = int(np.argmin(vol.shape))
        k = int(np.argmax(np.moveaxis(m, ax, 0).reshape(vol.shape[ax], -1).astype(bool).sum(1)))
        sl, ms = np.take(vol, k, axis=ax), np.take(m, k, axis=ax)
        fig, a = plt.subplots(1, 2, figsize=(9, 4.5))
        a[0].imshow(np.rot90(sl), cmap="gray"); a[0].set_title(f"pac {pid}, fatia {k} (eixo {ax})")
        a[1].imshow(np.rot90(sl), cmap="gray")
        a[1].imshow(np.rot90(np.ma.masked_equal(ms, 0)), cmap="tab10", alpha=0.5, interpolation="nearest")
        a[1].set_title("sobreposição da máscara")
        for x in a:
            x.axis("off")
        fig.tight_layout(); fig.savefig(args.save_png, dpi=110)
        print(f"Figura salva em {args.save_png}")


if __name__ == "__main__":
    main()

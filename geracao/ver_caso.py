"""
Mostra as fatias pré-processadas de um paciente com a máscara sobreposta (conferência visual).

Uso:
    python ver_caso.py --data_dir ..\\data_umd --patient 45 46 1
Gera ver_caso_<id>.png para cada paciente.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="../data_umd")
    ap.add_argument("--patient", nargs="+", required=True)
    ap.add_argument("--max_slices", type=int, default=8)
    args = ap.parse_args()
    d = Path(args.data_dir)
    df = pd.read_csv(d / "metadata.csv", dtype={"patient_id": str})
    for pid in args.patient:
        g = df[df["patient_id"] == pid].sort_values("slice_idx")
        if g.empty:
            print(f"paciente {pid} não está no metadata.csv")
            continue
        g = g.iloc[np.linspace(0, len(g) - 1, min(args.max_slices, len(g))).astype(int)]
        fig, axes = plt.subplots(2, len(g), figsize=(2.3 * len(g), 4.8), squeeze=False)
        for j, (_, r) in enumerate(g.iterrows()):
            z = np.load(d / r["path"])
            im, m = z["image"].astype(np.float32), z["mask"]
            axes[0, j].imshow(im, cmap="gray", vmin=-1, vmax=1)
            axes[0, j].set_title(f"fatia {r['slice_idx']}\n{r['figo_class']}", fontsize=7)
            axes[1, j].imshow(im, cmap="gray", vmin=-1, vmax=1)
            axes[1, j].imshow(np.ma.masked_equal(m, 0), cmap="tab10", vmin=0, vmax=9, alpha=0.5,
                              interpolation="nearest")
            for a in axes[:, j]:
                a.axis("off")
        fig.suptitle(f"Paciente {pid} (linha 2: máscara sobreposta — deve contornar útero/mioma)")
        fig.tight_layout()
        out = f"ver_caso_{pid}.png"
        fig.savefig(out, dpi=110)
        plt.close(fig)
        print("salvo:", out)


if __name__ == "__main__":
    main()

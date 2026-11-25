"""
Monta os manifestos de treino HÍBRIDO (reais + sintéticas) para o classificador da dupla.

Saída: <data_dir>/train_hybrid_rXXX.csv contendo
    - TODAS as linhas reais (train, val e test, inalteradas);
    - as linhas sintéticas (sempre split='train').
Assim o classificador usa sempre o mesmo código:
    UMDSlices(data_dir, split='train', manifest='train_hybrid_r050.csv')   # treino híbrido
    UMDSlices(data_dir, split='test')                                       # teste 100% real

Exemplo:
    python make_hybrid_manifest.py --data_dir data_umd --synth_dir synth
"""
import argparse
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data_umd")
    ap.add_argument("--synth_dir", default="synth")
    args = ap.parse_args()
    data_dir, synth_dir = Path(args.data_dir), Path(args.synth_dir)
    real = pd.read_csv(data_dir / "metadata.csv", dtype={"patient_id": str})
    for f in sorted(synth_dir.glob("synthetic_r*.csv")):
        syn = pd.read_csv(f, dtype={"patient_id": str, "source_patient": str})
        # segurança: nenhuma sintética pode vir de máscara de paciente de val/teste
        bad = set(syn["source_patient"]) & set(real.loc[real["split"] != "train", "patient_id"])
        assert not bad, f"vazamento! sintéticas derivadas de pacientes fora do treino: {bad}"
        out = pd.concat([real, syn[real.columns.intersection(syn.columns)]], ignore_index=True)
        name = f.name.replace("synthetic_", "train_hybrid_")
        out.to_csv(data_dir / name, index=False)
        n_tr = (out["split"] == "train").sum()
        print(f"{name}: {len(syn)} sintéticas + {(real['split'] == 'train').sum()} reais = {n_tr} no treino")


if __name__ == "__main__":
    main()

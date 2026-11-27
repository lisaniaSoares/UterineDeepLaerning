
from pathlib import Path
from collections import defaultdict
import re
import csv
import shutil
import random
import tempfile

import numpy as np
import nibabel as nib


# ============================================================
# CONFIGURAÇÕES
# ============================================================

DATA_DIR = Path("data/raw/UMD")
OUTPUT_DIR = Path("results/prepared")

LABEL_MIOMA = 3

TEST_RATIO = 0.20
VALIDATION_RATIO = 0.20  # Proporção dos pacientes restantes
RANDOM_SEED = 42


# ============================================================
# IDENTIFICAÇÃO DOS ARQUIVOS
# ============================================================

PATIENT_PATTERN = re.compile(r"UMD_\d+_\d+", re.IGNORECASE)


def patient_id(path):

    match = PATIENT_PATTERN.search(path.name)

    if match:
        return match.group(0)

    match = PATIENT_PATTERN.search(str(path.parent))

    return match.group(0) if match else None


def is_segmentation(path):

    name = path.name.lower()

    return (
        name.endswith("_seg.nii")
        or name.endswith("_seg.nii.gz")
        or name.endswith("_seq.nii")
        or name.endswith("_seq.nii.gz")
    )


def is_t2_image(path):

    name = path.name.lower()

    return (
        not is_segmentation(path)
        and "t2" in name
        and (
            name.endswith(".nii")
            or name.endswith(".nii.gz")
        )
    )


def find_nifti_files(directory):

    files = {}

    for path in directory.rglob("*"):

        if not path.is_file():
            continue

        name = path.name.lower()

        if name.endswith(".nii.gz"):
            key = str(path)[:-7]

        elif name.endswith(".nii"):
            key = str(path)[:-4]

        else:
            continue

        if key not in files or name.endswith(".nii.gz"):
            files[key] = path

    return list(files.values())


# ============================================================
# LEITURA DOS ARQUIVOS NIFTI
# ============================================================

def load_nifti(path):

    def read_data(file_path):

        img = nib.load(str(file_path))

        data = np.asanyarray(img.dataobj).copy()
        affine = img.affine.copy()
        header = img.header.copy()

        return data, affine, header

    try:

        data, affine, header = read_data(path)

    except Exception:

        if not path.name.lower().endswith(".nii.gz"):
            raise

        with open(path, "rb") as f:
            magic = f.read(2)

        if magic == b"\x1f\x8b":
            raise

        with tempfile.TemporaryDirectory() as tmp:

            temp_path = Path(tmp) / "temporary.nii"

            shutil.copyfile(path, temp_path)

            data, affine, header = read_data(temp_path)

    return nib.Nifti1Image(data, affine, header)


# ============================================================
# PAREAMENTO DAS IMAGENS E SEGMENTAÇÕES
# ============================================================

def pair_files(files):

    images = defaultdict(list)
    segmentations = defaultdict(list)

    for path in files:

        pid = patient_id(path)

        if pid is None:
            continue

        if is_segmentation(path):
            segmentations[pid].append(path)

        elif is_t2_image(path):
            images[pid].append(path)

    pairs = []

    for pid, seg_files in segmentations.items():

        image_files = images.get(pid, [])

        if not image_files:

            print(f"[AVISO] Sem imagem T2: {pid}")
            continue

        if len(image_files) > 1:

            print(f"[AVISO] Múltiplas imagens T2: {pid}")
            continue

        image_path = image_files[0]

        for seg_path in seg_files:

            pairs.append({
                "patient": pid,
                "image": image_path,
                "segmentation": seg_path
            })

    return pairs


# ============================================================
# DIVISÃO TREINO / VALIDAÇÃO / TESTE
# ============================================================

def split_patients(pairs):

    patients = sorted(set(
        pair["patient"] for pair in pairs
    ))

    rng = random.Random(RANDOM_SEED)
    rng.shuffle(patients)

    n_test = round(len(patients) * TEST_RATIO)

    test_patients = set(patients[:n_test])

    remaining = patients[n_test:]

    n_val = round(len(remaining) * VALIDATION_RATIO)

    val_patients = set(remaining[:n_val])

    train_patients = set(remaining[n_val:])

    return train_patients, val_patients, test_patients


# ============================================================
# GERAÇÃO E SALVAMENTO DA IMAGEM E MÁSCARA
# ============================================================

def save_pair(pair, split):

    image_path = pair["image"]
    seg_path = pair["segmentation"]

    image = load_nifti(image_path)
    seg_img = load_nifti(seg_path)

    image_data = image.get_fdata(dtype=np.float32)
    seg_data = np.asarray(seg_img.dataobj)

    if image_data.ndim != 3 or seg_data.ndim != 3:

        raise ValueError(
            f"Volume não é 3D: {pair['patient']}"
        )

    if image_data.shape != seg_data.shape:

        raise ValueError(
            f"Dimensões incompatíveis: {pair['patient']}"
        )

    # Apenas avisa sobre diferenças de affine.
    # Não altera nem reamostra os volumes.
    if not np.allclose(
        image.affine,
        seg_img.affine,
        atol=1e-4
    ):

        print(
            f"[AVISO] Affines diferentes: {pair['patient']}"
        )

    # Cria máscara binária:
    # Mioma = 1
    # Demais regiões = 0

    mask = (seg_data == LABEL_MIOMA).astype(np.uint8)

    # Identifica o nome do caso
    case_name = seg_path.name

    if case_name.lower().endswith(".nii.gz"):
        case_name = case_name[:-7]
    else:
        case_name = case_name[:-4]

    # Diretórios de saída
    image_dir = OUTPUT_DIR / split / "images"
    mask_dir = OUTPUT_DIR / split / "masks"

    image_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    # Salva imagem original
    image_header = image.header.copy()
    image_header.set_data_dtype(np.float32)

    image_nifti = nib.Nifti1Image(
        image_data,
        image.affine,
        image_header
    )

    nib.save(
        image_nifti,
        image_dir / f"{case_name}.nii.gz"
    )

    # Salva máscara binária
    mask_header = seg_img.header.copy()
    mask_header.set_data_dtype(np.uint8)

    mask_nifti = nib.Nifti1Image(
        mask,
        seg_img.affine,
        mask_header
    )

    nib.save(
        mask_nifti,
        mask_dir / f"{case_name}_mask.nii.gz"
    )

    return int(mask.sum())


# ============================================================
# EXECUÇÃO PRINCIPAL
# ============================================================

def main():

    print("\nLOCALIZANDO ARQUIVOS...")

    files = find_nifti_files(DATA_DIR)

    print(f"Total de arquivos NIfTI: {len(files)}")

    pairs = pair_files(files)

    print(f"Total de pares encontrados: {len(pairs)}")

    if not pairs:
        raise RuntimeError(
            "Nenhum par imagem/segmentação encontrado."
        )

    # Divide os pacientes
    train, val, test = split_patients(pairs)

    print("\nDIVISÃO DOS PACIENTES")
    print(f"Treino: {len(train)}")
    print(f"Validação: {len(val)}")
    print(f"Teste: {len(test)}")

    manifest = []

    success = 0
    errors = 0

    split_patients_map = {
        "train": train,
        "val": val,
        "test": test
    }

    # Processa cada par
    for i, pair in enumerate(pairs, start=1):

        pid = pair["patient"]

        if pid in train:
            split = "train"

        elif pid in val:
            split = "val"

        else:
            split = "test"

        try:

            n_voxels = save_pair(pair, split)

            manifest.append({
                "patient": pid,
                "image": str(pair["image"]),
                "segmentation": str(pair["segmentation"]),
                "split": split,
                "mioma_voxels": n_voxels
            })

            success += 1

        except Exception as e:

            print(f"\n[ERRO] {pair['segmentation']}")
            print(e)

            errors += 1

        if i % 20 == 0:
            print(f"Processados: {i}/{len(pairs)}")

    # Salva manifesto
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = OUTPUT_DIR / "dataset_split.csv"

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "patient",
                "image",
                "segmentation",
                "split",
                "mioma_voxels"
            ]
        )

        writer.writeheader()
        writer.writerows(manifest)

    # Resumo
    print("\n" + "=" * 50)
    print("PROCESSAMENTO FINALIZADO")
    print("=" * 50)

    print(f"Segmentações processadas: {success}")
    print(f"Erros: {errors}")

    for split in ["train", "val", "test"]:

        cases = [
            row for row in manifest
            if row["split"] == split
        ]

        print(f"\n{split.upper()}")
        print(f"Casos: {len(cases)}")
        print(
            "Casos com mioma:",
            sum(row["mioma_voxels"] > 0 for row in cases)
        )

    print(f"\nResultados salvos em: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

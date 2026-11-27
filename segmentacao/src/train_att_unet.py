
from pathlib import Path
import random
import copy
import csv

import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader, Sampler
from tqdm import tqdm


# ============================================================
# CONFIGURAÇÕES
# ============================================================

DATA_DIR = Path("results/prepared")
OUTPUT_DIR = Path("results/attention_unet2d")

IMG_SIZE = 320
BATCH_SIZE = 4
EPOCHS = 30
LEARNING_RATE = 1e-3
PATIENCE = 7

RANDOM_SEED = 42

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)

print("Dispositivo:", DEVICE)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# IDENTIFICAÇÃO DOS CASOS
# ============================================================

def get_cases(split):

    image_dir = DATA_DIR / split / "images"
    mask_dir = DATA_DIR / split / "masks"

    cases = []

    for mask_path in sorted(mask_dir.glob("*_mask.nii.gz")):

        case_name = mask_path.name.replace(
            "_mask.nii.gz", ""
        )

        image_path = image_dir / f"{case_name}.nii.gz"

        if not image_path.exists():
            print("[AVISO] Imagem não encontrada:", case_name)
            continue

        image_nii = nib.load(str(image_path))
        mask_nii = nib.load(str(mask_path))

        if len(image_nii.shape) != 3:
            print("[AVISO] Imagem não é 3D:", case_name)
            continue

        if image_nii.shape != mask_nii.shape:
            print("[AVISO] Dimensões diferentes:", case_name)
            continue

        cases.append({
            "name": case_name,
            "image": image_path,
            "mask": mask_path,
            "shape": image_nii.shape
        })

    return cases


train_cases = get_cases("train")
val_cases = get_cases("val")
test_cases = get_cases("test")

print("\nCASOS ENCONTRADOS")
print("Treino:", len(train_cases))
print("Validação:", len(val_cases))
print("Teste:", len(test_cases))

if not train_cases or not val_cases or not test_cases:
    raise RuntimeError("Uma das divisões está vazia.")


# ============================================================
# NORMALIZAÇÃO DAS IMAGENS
# ============================================================

def normalize_image(image):

    image = np.nan_to_num(
        image,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    p1, p99 = np.percentile(image, [1, 99])

    if p99 <= p1:
        return np.zeros_like(image, dtype=np.float32)

    image = np.clip(image, p1, p99)

    image = (image - p1) / (p99 - p1)

    return image.astype(np.float32)


# ============================================================
# DATASET 2D
# ============================================================

class MRI2DDataset(Dataset):

    def __init__(self, cases):

        self.cases = cases

        self.records_by_case = []

        self.records = []

        for case_idx, case in enumerate(cases):

            mask_nii = nib.load(str(case["mask"]))

            depth = case["shape"][2]

            case_records = []

            for z in range(depth):

                mask_slice = np.asarray(
                    mask_nii.dataobj[:, :, z]
                )

                has_mioma = np.any(mask_slice > 0)

                record = {
                    "case_idx": case_idx,
                    "slice_idx": z,
                    "has_mioma": has_mioma
                }

                self.records.append(record)
                case_records.append(len(self.records) - 1)

            self.records_by_case.append(case_records)

        self.current_case = None
        self.current_image = None
        self.current_mask = None

    def __len__(self):
        return len(self.records)

    def load_case(self, case_idx):

        if self.current_case == case_idx:
            return

        case = self.cases[case_idx]

        image_nii = nib.load(str(case["image"]))
        mask_nii = nib.load(str(case["mask"]))

        self.current_image = image_nii.get_fdata(
            dtype=np.float32
        )

        self.current_mask = np.asarray(
            mask_nii.dataobj
        )

        self.current_case = case_idx

    def __getitem__(self, index):

        record = self.records[index]

        case_idx = record["case_idx"]
        z = record["slice_idx"]

        self.load_case(case_idx)

        image_slice = self.current_image[:, :, z]
        mask_slice = self.current_mask[:, :, z]

        # Normalização da imagem
        image_slice = normalize_image(image_slice)

        # Máscara binária
        mask_slice = (mask_slice > 0).astype(np.float32)

        # Converter para tensores
        image_tensor = torch.from_numpy(
            image_slice.copy()
        ).unsqueeze(0)

        mask_tensor = torch.from_numpy(
            mask_slice.copy()
        ).unsqueeze(0)

        # Redimensionamento da imagem
        image_tensor = F.interpolate(
            image_tensor.unsqueeze(0),
            size=(IMG_SIZE, IMG_SIZE),
            mode="bilinear",
            align_corners=False
        ).squeeze(0)

        # Redimensionamento da máscara
        mask_tensor = F.interpolate(
            mask_tensor.unsqueeze(0),
            size=(IMG_SIZE, IMG_SIZE),
            mode="nearest"
        ).squeeze(0)

        return image_tensor, mask_tensor


# ============================================================
# BATCH SAMPLER
# Mantém os cortes de um mesmo paciente agrupados.
# ============================================================

class CaseBatchSampler(Sampler):

    def __init__(self, dataset, batch_size, shuffle=False):

        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle

    def __iter__(self):

        case_order = list(
            range(len(self.dataset.records_by_case))
        )

        if self.shuffle:
            random.shuffle(case_order)

        for case_idx in case_order:

            indices = self.dataset.records_by_case[case_idx].copy()

            if self.shuffle:
                random.shuffle(indices)

            for start in range(0, len(indices), self.batch_size):

                yield indices[start:start + self.batch_size]

    def __len__(self):

        return sum(
            (len(indices) + self.batch_size - 1)
            // self.batch_size
            for indices in self.dataset.records_by_case
        )


# ============================================================
# ATTENTION U-NET 2D
# ============================================================

# ------------------------------------------------------------
# BLOCO CONVOLUCIONAL
# ------------------------------------------------------------

class DoubleConv(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()

        self.block = nn.Sequential(

            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):

        return self.block(x)


# ------------------------------------------------------------
# ENCODER
# ------------------------------------------------------------

class Down(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()

        self.block = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):

        return self.block(x)


# ------------------------------------------------------------
# ATTENTION GATE
# ------------------------------------------------------------

class AttentionGate(nn.Module):

    def __init__(
        self,
        gate_channels,
        skip_channels,
        inter_channels
    ):

        super().__init__()

        # Características do decoder
        self.W_g = nn.Sequential(

            nn.Conv2d(
                gate_channels,
                inter_channels,
                kernel_size=1,
                bias=False
            ),

            nn.BatchNorm2d(inter_channels)
        )

        # Características do encoder
        self.W_x = nn.Sequential(

            nn.Conv2d(
                skip_channels,
                inter_channels,
                kernel_size=1,
                bias=False
            ),

            nn.BatchNorm2d(inter_channels)
        )

        # Mapa de atenção
        self.psi = nn.Sequential(

            nn.Conv2d(
                inter_channels,
                1,
                kernel_size=1,
                bias=True
            ),

            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):

        # g: características do decoder
        # x: características do encoder

        g1 = self.W_g(g)
        x1 = self.W_x(x)

        attention = self.relu(g1 + x1)

        attention = self.psi(attention)

        # Aplicar atenção nas características do encoder
        return x * attention


# ------------------------------------------------------------
# DECODER COM ATTENTION
# ------------------------------------------------------------

class AttentionUp(nn.Module):

    def __init__(
        self,
        in_channels,
        skip_channels,
        out_channels
    ):

        super().__init__()

        self.attention = AttentionGate(
            gate_channels=in_channels,
            skip_channels=skip_channels,
            inter_channels=max(skip_channels // 2, 1)
        )

        self.conv = DoubleConv(
            in_channels + skip_channels,
            out_channels
        )

    def forward(self, x, skip):

        # Upsampling
        x = F.interpolate(
            x,
            size=skip.shape[-2:],
            mode="bilinear",
            align_corners=False
        )

        # Attention Gate
        skip = self.attention(x, skip)

        # Concatenação
        x = torch.cat([skip, x], dim=1)

        return self.conv(x)


# ------------------------------------------------------------
# ARQUITETURA COMPLETA
# ------------------------------------------------------------

class AttentionUNet(nn.Module):

    def __init__(self):

        super().__init__()

        # Encoder
        self.inc = DoubleConv(1, 16)

        self.down1 = Down(16, 32)
        self.down2 = Down(32, 64)
        self.down3 = Down(64, 128)
        self.down4 = Down(128, 256)

        # Decoder
        self.up4 = AttentionUp(256, 128, 128)
        self.up3 = AttentionUp(128, 64, 64)
        self.up2 = AttentionUp(64, 32, 32)
        self.up1 = AttentionUp(32, 16, 16)

        # Saída binária
        self.outc = nn.Conv2d(
            16,
            1,
            kernel_size=1
        )

    def forward(self, x):

        # Encoder
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        # Decoder com atenção
        x = self.up4(x5, x4)
        x = self.up3(x, x3)
        x = self.up2(x, x2)
        x = self.up1(x, x1)

        return self.outc(x)


# ============================================================
# INICIALIZAÇÃO E TESTE DA ARQUITETURA
# ============================================================

model = AttentionUNet().to(DEVICE)

total_params = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

print("\nARQUITETURA")
print("Modelo: Attention U-Net 2D")
print(f"Parâmetros treináveis: {total_params:,}")

dummy = torch.randn(
    2, 1, IMG_SIZE, IMG_SIZE
).to(DEVICE)

model.eval()

with torch.no_grad():

    output = model(dummy)

print("Entrada:", tuple(dummy.shape))
print("Saída:", tuple(output.shape))

assert output.shape == dummy.shape, (
    "Erro: dimensões de saída diferentes da entrada."
)

print("Attention U-Net funcionando corretamente!")

del dummy, output

model.train()


# ============================================================
# FUNÇÕES DE LOSS E MÉTRICAS
# ============================================================

def dice_loss(logits, targets, smooth=1e-6):

    probs = torch.sigmoid(logits)

    intersection = (probs * targets).sum()

    denominator = probs.sum() + targets.sum()

    dice = (
        2 * intersection + smooth
    ) / (
        denominator + smooth
    )

    return 1 - dice


def calculate_dice(intersection, denominator):

    return (
        2 * intersection + 1e-7
    ) / (
        denominator + 1e-7
    )


def evaluate(model, loader, bce_loss):

    model.eval()

    total_loss = 0

    intersection = 0
    denominator = 0

    with torch.no_grad():

        for images, masks in loader:

            images = images.to(DEVICE)
            masks = masks.to(DEVICE)

            logits = model(images)

            loss = (
                0.5 * bce_loss(logits, masks)
                + 0.5 * dice_loss(logits, masks)
            )

            total_loss += loss.item()

            predictions = (
                torch.sigmoid(logits) > 0.5
            ).float()

            intersection += (
                predictions * masks
            ).sum().item()

            denominator += (
                predictions.sum() + masks.sum()
            ).item()

    avg_loss = total_loss / max(len(loader), 1)

    dice = calculate_dice(
        intersection,
        denominator
    )

    return avg_loss, dice


# ============================================================
# PREPARAÇÃO DOS DATASETS
# ============================================================

train_dataset = MRI2DDataset(train_cases)
val_dataset = MRI2DDataset(val_cases)

train_sampler = CaseBatchSampler(
    train_dataset,
    BATCH_SIZE,
    shuffle=True
)

val_sampler = CaseBatchSampler(
    val_dataset,
    BATCH_SIZE,
    shuffle=False
)

train_loader = DataLoader(
    train_dataset,
    batch_sampler=train_sampler,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

val_loader = DataLoader(
    val_dataset,
    batch_sampler=val_sampler,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

print("\nCORTES")
print("Treino:", len(train_dataset))
print("Validação:", len(val_dataset))

print("\nBATCHES")
print("Treino:", len(train_loader))
print("Validação:", len(val_loader))


# ============================================================
# TREINAMENTO
# ============================================================

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)

# Peso maior para pixels positivos
bce_loss = nn.BCEWithLogitsLoss(
    pos_weight=torch.tensor(
        [5.0],
        device=DEVICE
    )
)

best_dice = -1
best_weights = None
epochs_without_improvement = 0

history = {
    "train_loss": [],
    "val_loss": [],
    "val_dice": []
}

for epoch in range(EPOCHS):

    model.train()

    running_loss = 0

    progress = tqdm(
        train_loader,
        desc=f"Época {epoch + 1}/{EPOCHS}"
    )

    for images, masks in progress:

        images = images.to(DEVICE)
        masks = masks.to(DEVICE)

        optimizer.zero_grad()

        logits = model(images)

        loss_bce = bce_loss(logits, masks)
        loss_dice = dice_loss(logits, masks)

        loss = 0.5 * loss_bce + 0.5 * loss_dice

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        progress.set_postfix(
            loss=f"{loss.item():.4f}"
        )

    train_loss = running_loss / max(len(train_loader), 1)

    val_loss, val_dice = evaluate(
        model,
        val_loader,
        bce_loss
    )

    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)
    history["val_dice"].append(val_dice)

    print(
        f"\nÉpoca {epoch + 1}: "
        f"Train Loss={train_loss:.4f} | "
        f"Val Loss={val_loss:.4f} | "
        f"Val Dice={val_dice:.4f}"
    )

    # Salvar melhor modelo
    if val_dice > best_dice:

        best_dice = val_dice

        best_weights = copy.deepcopy(
            model.state_dict()
        )

        torch.save(
            {
                "model_state_dict": best_weights,
                "model_name": "AttentionUNet",
                "img_size": IMG_SIZE,
                "best_val_dice": best_dice,
                "epoch": epoch + 1
            },
            OUTPUT_DIR / "best_model.pt"
        )

        epochs_without_improvement = 0

        print("Melhor modelo salvo!")

    else:

        epochs_without_improvement += 1

    if epochs_without_improvement >= PATIENCE:

        print("\nEarly stopping!")
        break


# ============================================================
# CARREGAR MELHOR MODELO
# ============================================================

checkpoint = torch.load(
    OUTPUT_DIR / "best_model.pt",
    map_location=DEVICE
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

best_dice = checkpoint["best_val_dice"]

print("\nMelhor época:", checkpoint["epoch"])
print("Melhor Dice de validação:", best_dice)


# ============================================================
# SALVAR HISTÓRICO
# ============================================================

history_path = OUTPUT_DIR / "training_history.csv"

with open(
    history_path,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "epoch",
        "train_loss",
        "val_loss",
        "val_dice"
    ])

    for i in range(len(history["train_loss"])):

        writer.writerow([
            i + 1,
            history["train_loss"][i],
            history["val_loss"][i],
            history["val_dice"][i]
        ])


# ============================================================
# GRÁFICOS DO TREINAMENTO
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

epochs_range = range(1, len(history["train_loss"]) + 1)

axes[0].plot(
    epochs_range,
    history["train_loss"],
    label="Treino"
)

axes[0].plot(
    epochs_range,
    history["val_loss"],
    label="Validação"
)

axes[0].set_title("Loss")
axes[0].set_xlabel("Época")
axes[0].set_ylabel("Loss")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(
    epochs_range,
    history["val_dice"],
    label="Validação"
)

axes[1].set_title("Dice")
axes[1].set_xlabel("Época")
axes[1].set_ylabel("Dice")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "training_history.png",
    dpi=150
)

plt.show()


# ============================================================
# GERAR MÁSCARAS DO TESTE
# ============================================================

def predict_volume(model, case):

    model.eval()

    image_nii = nib.load(str(case["image"]))
    mask_nii = nib.load(str(case["mask"]))

    image_volume = image_nii.get_fdata(
        dtype=np.float32
    )

    true_mask = np.asarray(
        mask_nii.dataobj
    ) > 0

    height, width, depth = image_volume.shape

    predicted_volume = np.zeros(
        image_volume.shape,
        dtype=np.uint8
    )

    with torch.no_grad():

        for z in range(depth):

            image_slice = normalize_image(
                image_volume[:, :, z]
            )

            tensor = torch.from_numpy(
                image_slice.copy()
            ).unsqueeze(0).unsqueeze(0)

            tensor = F.interpolate(
                tensor,
                size=(IMG_SIZE, IMG_SIZE),
                mode="bilinear",
                align_corners=False
            ).to(DEVICE)

            logits = model(tensor)

            probabilities = torch.sigmoid(logits)

            # Retornar ao tamanho original
            probabilities = F.interpolate(
                probabilities,
                size=(height, width),
                mode="bilinear",
                align_corners=False
            )

            prediction = (
                probabilities[0, 0].cpu().numpy() > 0.5
            )

            predicted_volume[:, :, z] = prediction.astype(
                np.uint8
            )

    # Salvar NIfTI usando geometria original
    header = image_nii.header.copy()
    header.set_data_dtype(np.uint8)

    output_nii = nib.Nifti1Image(
        predicted_volume,
        image_nii.affine,
        header
    )

    prediction_dir = OUTPUT_DIR / "predictions" / "test"
    prediction_dir.mkdir(parents=True, exist_ok=True)

    nib.save(
        output_nii,
        prediction_dir / f"{case['name']}_pred.nii.gz"
    )

    # Métricas por volume
    intersection = np.logical_and(
        predicted_volume > 0,
        true_mask
    ).sum()

    pred_sum = (predicted_volume > 0).sum()
    true_sum = true_mask.sum()

    dice = (
        2 * intersection + 1e-7
    ) / (
        pred_sum + true_sum + 1e-7
    )

    union = np.logical_or(
        predicted_volume > 0,
        true_mask
    ).sum()

    iou = (
        intersection + 1e-7
    ) / (
        union + 1e-7
    )

    return dice, iou, predicted_volume, true_mask


# ============================================================
# AVALIAÇÃO FINAL
# ============================================================

results = []

for case in tqdm(test_cases, desc="Teste"):

    dice, iou, prediction, target = predict_volume(
        model,
        case
    )

    results.append({
        "patient": case["name"],
        "dice": float(dice),
        "iou": float(iou)
    })

    print(
        f"\n{case['name']} | "
        f"Dice: {dice:.4f} | IoU: {iou:.4f}"
    )


# ============================================================
# SALVAR RESULTADOS
# ============================================================

csv_path = OUTPUT_DIR / "test_metrics.csv"

with open(
    csv_path,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=["patient", "dice", "iou"]
    )

    writer.writeheader()
    writer.writerows(results)


# ============================================================
# RESULTADOS FINAIS
# ============================================================

mean_dice = np.mean([
    r["dice"] for r in results
])

mean_iou = np.mean([
    r["iou"] for r in results
])

median_dice = np.median([
    r["dice"] for r in results
])

median_iou = np.median([
    r["iou"] for r in results
])

print("\n" + "=" * 55)
print("RESULTADO FINAL - ATTENTION U-NET 2D")
print("=" * 55)

print(f"Melhor Dice validação: {best_dice:.4f}")

print(f"Dice médio teste:     {mean_dice:.4f}")
print(f"Dice mediano teste:   {median_dice:.4f}")

print(f"IoU médio teste:      {mean_iou:.4f}")
print(f"IoU mediano teste:    {median_iou:.4f}")

print("\nPacientes avaliados:", len(results))

print("\nModelo salvo em:")
print(OUTPUT_DIR / "best_model.pt")

print("\nMáscaras previstas em:")
print(OUTPUT_DIR / "predictions" / "test")

print("\nMétricas em:")
print(csv_path)

print("\nHistórico em:")
print(history_path)

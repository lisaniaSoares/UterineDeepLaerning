"""
ETAPA 1 — Pré-processamento do UMD (Uterine Myoma MRI Dataset).

Volume 3D (NIfTI) + máscara  ->  fatias sagitais 2D recortadas na ROI do útero,
normalizadas em [-1, 1], redimensionadas para SxS, salvas em .npz, com:

    <out_dir>/slices/<paciente>_<fatia>.npz   (image: float16 SxS, mask: uint8 SxS)
    <out_dir>/metadata.csv                    (uma linha por fatia)
    <out_dir>/splits.csv                      (paciente -> train/val/test)
    <out_dir>/classes.json                    (nome das classes e contagens)
    <out_dir>/previews/*.png                  (conferência visual)

A divisão treino/val/teste é feita POR PACIENTE e estratificada pela classe FIGO.
Para que você e sua dupla usem exatamente a mesma divisão, rode uma vez e
compartilhe o `splits.csv` (ou passe `--splits_csv` para reaproveitar um existente).

Exemplo:
    python preprocess.py --root /dados/UMD --labels /dados/UMD/figo.xlsx \
        --id_col paciente --figo_col FIGO --out_dir data_umd --grouping clinical
"""
from __future__ import annotations

import argparse
import json
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import common
import config

MASK_KEYWORDS = ("label", "mask", "seg", "annot")


# ---------------------------------------------------------------------------
# Descoberta dos arquivos
# ---------------------------------------------------------------------------
def find_nifti_pairs(root: str, id_regex: str | None = None):
    """Procura recursivamente arquivos .nii/.nii.gz e forma pares (imagem, máscara).

    Um arquivo é considerado máscara se o caminho contém 'label', 'mask', 'seg' ou 'annot'.
    Retorna (pares, avisos) com pares = [(id_paciente, caminho_imagem, caminho_mascara)].
    """
    root = Path(root)
    images, masks = defaultdict(list), defaultdict(list)
    for p in sorted(root.rglob("*")):
        name = p.name.lower()
        if not (name.endswith(".nii") or name.endswith(".nii.gz")):
            continue
        rel = str(p.relative_to(root))
        pid = common.id_from_path(rel, id_regex)
        if any(k in rel.lower() for k in MASK_KEYWORDS):
            masks[pid].append(p)
        else:
            images[pid].append(p)

    pairs, warns = [], []
    for pid in sorted(set(images) | set(masks), key=lambda s: (len(s), s)):
        # caso sem palavra-chave de máscara no nome: se houver exatamente 2 NIfTI e só um
        # deles tiver "t2" no nome, ele é a imagem e o outro é a máscara.
        if pid not in masks and len(images.get(pid, [])) == 2:
            t2 = [f for f in images[pid] if "t2" in f.name.lower()]
            if len(t2) == 1:
                other = [f for f in images[pid] if f is not t2[0]][0]
                images[pid], masks[pid] = [t2[0]], [other]
                warns.append(f"[{pid}] máscara deduzida pelo nome: imagem={t2[0].name} "
                             f"mascara={other.name} (CONFIRA)")
        if pid not in images or pid not in masks:
            warns.append(f"[{pid}] sem par imagem/máscara (img={len(images.get(pid, []))}, "
                         f"mask={len(masks.get(pid, []))})")
            continue
        if len(images[pid]) > 1 or len(masks[pid]) > 1:
            warns.append(f"[{pid}] mais de um arquivo; usando o primeiro de cada: "
                         f"{images[pid][0].name}, {masks[pid][0].name}")
        pairs.append((pid, images[pid][0], masks[pid][0]))
    return pairs, warns


def _read_nii(path):
    """Abre um NIfTI mesmo se a extensão mentir (.nii.gz sem compactação ou vice-versa)."""
    import nibabel as nib

    try:
        return nib.load(str(path))
    except Exception:
        import gzip
        raw = Path(path).read_bytes()
        if raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)
        return nib.Nifti1Image.from_bytes(raw)


def load_pair(img_path, mask_path):
    """Carrega imagem e máscara e reorienta AS DUAS com a orientação da IMAGEM.

    Por quê: em 33 casos do UMD a máscara foi salva sem a orientação correta no cabeçalho.
    Os voxels estão na mesma grade da imagem, mas reorientar cada arquivo pelo próprio
    cabeçalho deixaria a máscara desalinhada. Usar o cabeçalho da imagem para ambas garante
    que o voxel (i, j, k) da máscara continue rotulando o voxel (i, j, k) da imagem.
    Retorna (imagem, mascara, espaçamento_mm, cabecalhos_concordam).
    """
    import nibabel as nib
    from nibabel.orientations import apply_orientation, io_orientation

    im_nii, mk_nii = _read_nii(img_path), _read_nii(mask_path)
    im = np.asarray(im_nii.dataobj, dtype=np.float32)
    mk = np.asarray(mk_nii.dataobj)
    if im.ndim == 4:
        im = im[..., 0]
    if mk.ndim == 4:
        mk = mk[..., 0]
    if im.shape != mk.shape:
        raise ValueError(f"formas diferentes img{im.shape} vs mask{mk.shape}")
    ornt = io_orientation(im_nii.affine)
    im = apply_orientation(im, ornt)
    mk = apply_orientation(mk, ornt).astype(np.float32)
    # io_orientation: a linha i diz para qual eixo de SAÍDA vai o eixo de ENTRADA i
    z = im_nii.header.get_zooms()[:3]
    zooms_out = [0.0, 0.0, 0.0]
    for i in range(3):
        zooms_out[int(ornt[i, 0])] = float(z[i])
    zooms = tuple(zooms_out)
    agree = bool(np.allclose(im_nii.affine, mk_nii.affine, atol=1e-2))
    return np.ascontiguousarray(im), np.ascontiguousarray(mk), zooms, agree


def load_nifti(path):
    """Carrega NIfTI reorientado para RAS (canônico). Retorna (array, espaçamento_mm)."""
    import nibabel as nib  # import local: o resto do arquivo funciona sem nibabel

    try:
        nii = nib.load(str(path))
    except Exception:
        # Alguns arquivos do UMD têm extensão .nii.gz mas não estão compactados (ou o
        # contrário). Lê os bytes e decide pelo conteúdo, não pela extensão.
        import gzip
        raw = Path(path).read_bytes()
        if raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)
        nii = nib.Nifti1Image.from_bytes(raw)
    img = nib.as_closest_canonical(nii)
    data = np.asarray(img.dataobj, dtype=np.float32)
    if data.ndim == 4:  # alguns NIfTI vêm com 4ª dimensão unitária
        data = data[..., 0]
    zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
    return data, zooms


def load_labels(path, id_col, figo_col, multi_policy):
    """Lê a planilha (CSV ou Excel) com o tipo FIGO por paciente."""
    path = str(path)
    df = pd.read_excel(path) if path.lower().endswith((".xlsx", ".xls")) else pd.read_csv(path)
    if id_col not in df.columns or figo_col not in df.columns:
        raise ValueError(f"Colunas disponíveis: {list(df.columns)}")
    out = {}
    for _, row in df.iterrows():
        figo = common.parse_figo(row[figo_col], multi_policy)
        if figo is not None:
            out[common.normalize_id(row[id_col])] = figo
    return out


# ---------------------------------------------------------------------------
# Processamento de um volume
# ---------------------------------------------------------------------------
def remap_mask(mask_raw: np.ndarray, figo_from_mask: bool):
    """Valores brutos -> canais contíguos. Retorna (mask_canais, mask_figo_bruta|None)."""
    mask_raw = np.rint(mask_raw).astype(np.int32)
    out = np.zeros_like(mask_raw, dtype=np.uint8)
    unknown = set(np.unique(mask_raw).tolist())
    for raw, ch in config.RAW_MASK_TO_CHANNEL.items():
        out[mask_raw == raw] = ch
        unknown.discard(raw)
    figo_mask = None
    if figo_from_mask:
        figo_mask = np.zeros_like(mask_raw, dtype=np.int32)
        for raw in config.FIGO_MASK_VALUES:
            sel = mask_raw == raw
            out[sel] = config.MYOMA_CHANNEL
            figo_mask[sel] = raw
            unknown.discard(raw)
    if unknown:
        warnings.warn(f"Valores de máscara não mapeados (viram fundo): {sorted(unknown)}")
    return out, figo_mask


def geometric_figo_map(msk: np.ndarray, contact_px: int = config.GEOMETRY_CONTACT_PX):
    """Rótulo geométrico (aproximação do FIGO) para cada mioma, a partir da máscara.

    msk: [Z, H, W] com canais já remapeados (eixo 0 = fatias).
    Retorna (codes, rows): `codes` tem, em cada voxel de mioma, o código da classe do seu
    componente (ver config.GEOMETRY_CLASSES); `rows` descreve cada componente.
    """
    from scipy import ndimage

    myoma = msk == config.MYOMA_CHANNEL
    cavity = msk == 2
    uterus = np.isin(msk, config.UTERUS_CHANNELS)
    # "fora do útero" = fora do contorno externo. Preencher buracos fatia a fatia evita que
    # falhas de anotação DENTRO do útero (pixels 0 entre parede e mioma) contem como exterior.
    outside = ~np.stack([ndimage.binary_fill_holes(u) for u in uterus])
    # dilatação só no plano (fatias têm ~6,6 mm de espessura, muito mais que o pixel)
    plane = np.zeros((3, 3, 3), bool)
    plane[1] = ndimage.generate_binary_structure(2, 1)
    lab, n = ndimage.label(myoma, structure=np.ones((3, 3, 3), bool))
    codes = np.zeros(msk.shape, np.uint8)
    rows = []
    for k, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None:
            continue
        pad = contact_px + 1
        big = tuple(slice(max(0, s.start - (0 if i == 0 else pad)), s.stop + (0 if i == 0 else pad))
                    for i, s in enumerate(sl))
        comp = lab[big] == k
        ring = ndimage.binary_dilation(comp, structure=plane, iterations=contact_px) & ~comp
        touch_cav = bool((ring & cavity[big]).any())
        touch_out = bool((ring & outside[big]).any())
        code = 4 if (touch_cav and touch_out) else 1 if touch_cav else 3 if touch_out else 2
        codes[big][comp] = code
        rows.append(dict(component=k, voxels=int(comp.sum()), touches_cavity=touch_cav,
                         touches_outside=touch_out, geom_class=config.GEOMETRY_CLASSES[code]))
    return codes, rows


def to_display(slice2d: np.ndarray) -> np.ndarray:
    """Fatia sagital RAS [A-P, I-S] -> orientação de visualização (superior p/ cima,
    anterior à esquerda)."""
    return np.flip(slice2d.T, axis=(0, 1))


def square_roi_crop(img, msk, figo_m, spacing_inplane, margin, mode="mask", roi_mm=200.0):
    """Recorta todas as fatias com a MESMA caixa quadrada (em mm).

    mode='mask'  : caixa ao redor do útero anotado (+ margem). Usa a máscara verdadeira,
                   então numa tarefa de SEGMENTAÇÃO equivale a supor a ROI conhecida.
    mode='center': caixa fixa de `roi_mm` mm no centro da imagem, sem olhar a máscara
                   (não usa informação do rótulo -> avaliação de segmentação mais honesta).
    """
    uterus = np.isin(msk, config.UTERUS_CHANNELS)
    if not uterus.any():
        return None
    proj = uterus.any(axis=0)  # projeção ao longo das fatias -> [H, W]
    sy, sx = spacing_inplane
    if mode == "center":
        cy, cx = (proj.shape[0] - 1) / 2, (proj.shape[1] - 1) / 2
        side_mm = roi_mm
    else:
        rr, cc = np.where(proj)
        cy, cx = (rr.min() + rr.max()) / 2, (cc.min() + cc.max()) / 2
        side_mm = max((rr.max() - rr.min() + 1) * sy, (cc.max() - cc.min() + 1) * sx) * (1 + 2 * margin)
    hy, hx = int(round(side_mm / sy / 2)), int(round(side_mm / sx / 2))
    y0, y1 = int(round(cy)) - hy, int(round(cy)) + hy
    x0, x1 = int(round(cx)) - hx, int(round(cx)) + hx
    # padding se a caixa sair do volume
    H, W = proj.shape
    pad = ((0, 0), (max(0, -y0), max(0, y1 - H)), (max(0, -x0), max(0, x1 - W)))
    img = np.pad(img, pad, constant_values=-1.0)
    msk = np.pad(msk, pad, constant_values=0)
    if figo_m is not None:
        figo_m = np.pad(figo_m, pad, constant_values=0)
    y0, y1, x0, x1 = y0 + pad[1][0], y1 + pad[1][0], x0 + pad[2][0], x1 + pad[2][0]
    crop = (slice(None), slice(y0, y1), slice(x0, x1))
    return img[crop], msk[crop], (figo_m[crop] if figo_m is not None else None)


def process_volume(img, msk_raw, zooms, args):
    """Gera a lista de fatias 2D processadas de um paciente.

    Retorna lista de dicts {slice_idx, image, mask, myoma_px, figo_slice}.
    """
    axis = int(np.argmin(img.shape)) if args.slice_axis < 0 else args.slice_axis
    img = np.moveaxis(img, axis, 0)
    msk, figo_m = remap_mask(np.moveaxis(msk_raw, axis, 0), args.figo_from_mask)
    comp_rows = []
    if args.figo_from_geometry:
        figo_m, comp_rows = geometric_figo_map(msk)
    spacing = tuple(z for i, z in enumerate(zooms) if i != axis)
    if zooms[axis] < max(spacing):
        warnings.warn(f"Eixo das fatias ({axis}, {zooms[axis]:.2f} mm) não é o de maior espaçamento "
                      f"{zooms} — confira a orientação/espaçamento deste volume.")

    img = common.normalize_intensity(img, *args.clip_percentiles)
    cropped = square_roi_crop(img, msk, figo_m, spacing, args.roi_margin, args.roi_mode, args.roi_mm)
    if cropped is None:
        return [], comp_rows
    img, msk, figo_m = cropped

    S = args.image_size
    out = []
    for i in range(img.shape[0]):
        m = msk[i]
        if args.slice_mode == "myoma" and not (m == config.MYOMA_CHANNEL).any():
            continue
        if args.slice_mode == "uterus" and not np.isin(m, config.UTERUS_CHANNELS).any():
            continue
        im2 = common.resize2d(img[i], (S, S), order=1)
        m2 = common.resize2d(m, (S, S), order=0)
        f2 = common.resize2d(figo_m[i], (S, S), order=0) if figo_m is not None else None
        if axis == 0 and not args.no_display_orientation:
            im2, m2 = to_display(im2), to_display(m2)
            f2 = to_display(f2) if f2 is not None else None
        myoma_px = int((m2 == config.MYOMA_CHANNEL).sum())
        if args.slice_mode == "myoma" and myoma_px < args.min_myoma_pixels:
            continue
        figo_slice = None
        if f2 is not None:
            vals, cnts = np.unique(f2[f2 > 0], return_counts=True)
            if len(vals):
                code = int(vals[np.argmax(cnts)])  # mioma de maior área nesta fatia
                figo_slice = (config.GEOMETRY_CLASSES[code] if args.figo_from_geometry
                              else config.FIGO_MASK_VALUES[code])
        out.append(dict(slice_idx=i, image=np.ascontiguousarray(im2),
                        mask=np.ascontiguousarray(m2), myoma_px=myoma_px, figo_slice=figo_slice))
    return out, comp_rows


# ---------------------------------------------------------------------------
# Divisão por paciente
# ---------------------------------------------------------------------------
def patient_split(patient_cls: dict, test_frac: float, val_frac: float, seed: int) -> dict:
    """Divide pacientes em train/val/test estratificando pela classe."""
    pids = sorted(patient_cls)
    y = [patient_cls[p] for p in pids]

    def _split(items, labels, frac):
        try:
            return train_test_split(items, test_size=frac, random_state=seed, stratify=labels)
        except ValueError as e:
            warnings.warn(f"Estratificação impossível ({e}); usando divisão aleatória simples.")
            return train_test_split(items, test_size=frac, random_state=seed)

    trval, test = _split(pids, y, test_frac)
    split = {p: "test" for p in test}
    if val_frac > 0:
        y_trval = [patient_cls[p] for p in trval]
        train, val = _split(trval, y_trval, val_frac / (1 - test_frac))
        split.update({p: "val" for p in val})
    else:
        train = trval
    split.update({p: "train" for p in train})
    return split


def save_previews(df: pd.DataFrame, out_dir: Path, n_per_class: int = 6):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    prev = out_dir / "previews"
    prev.mkdir(exist_ok=True)
    for cls, g in df.groupby("figo_class"):
        g = g.sample(min(n_per_class, len(g)), random_state=0)
        fig, axes = plt.subplots(2, len(g), figsize=(2.2 * len(g), 4.6), squeeze=False)
        for j, (_, r) in enumerate(g.iterrows()):
            d = np.load(out_dir / r["path"])
            axes[0, j].imshow(d["image"].astype(np.float32), cmap="gray", vmin=-1, vmax=1)
            axes[1, j].imshow(d["mask"], cmap="tab10", vmin=0, vmax=9, interpolation="nearest")
            axes[0, j].set_title(f"pac {r['patient_id']}", fontsize=8)
            for a in axes[:, j]:
                a.axis("off")
        fig.suptitle(f"Classe: {cls}")
        fig.tight_layout()
        fig.savefig(prev / f"{cls}.png", dpi=110)
        plt.close(fig)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="pasta raiz do UMD (com os NIfTI)")
    ap.add_argument("--out_dir", default="data_umd")
    ap.add_argument("--labels", help="CSV/XLSX com o tipo FIGO por paciente")
    ap.add_argument("--id_col", default="patient_id")
    ap.add_argument("--figo_col", default="figo")
    ap.add_argument("--figo_from_mask", action="store_true",
                    help="tipo FIGO lido da máscara (ver config.FIGO_MASK_VALUES)")
    ap.add_argument("--figo_from_geometry", action="store_true",
                    help="sem planilha FIGO: classe derivada da posição do mioma na máscara "
                         "(ver config.GEOMETRY_CLASSES)")
    ap.add_argument("--multi_figo", choices=["first", "drop"], default="first",
                    help="o que fazer quando a planilha lista vários tipos para um paciente")
    ap.add_argument("--grouping", choices=["none", "clinical"], default="none")
    ap.add_argument("--min_patients_per_class", type=int, default=3)
    ap.add_argument("--id_regex", default=None, help="regex com 1 grupo para extrair o ID do caminho")
    ap.add_argument("--image_size", type=int, default=config.DEFAULT_IMAGE_SIZE)
    ap.add_argument("--roi_margin", type=float, default=config.DEFAULT_ROI_MARGIN)
    ap.add_argument("--roi_mode", choices=["mask", "center"], default="mask",
                    help="mask = recorte em volta do útero anotado; center = caixa fixa central")
    ap.add_argument("--roi_mm", type=float, default=200.0, help="lado da caixa em mm (roi_mode=center)")
    ap.add_argument("--clip_percentiles", type=float, nargs=2, default=config.DEFAULT_CLIP_PERCENTILES)
    ap.add_argument("--slice_axis", type=int, default=-1, help="-1 = eixo com menos voxels (sagital)")
    ap.add_argument("--slice_mode", choices=["myoma", "uterus", "all"], default="myoma")
    ap.add_argument("--min_myoma_pixels", type=int, default=config.DEFAULT_MIN_MYOMA_PIXELS)
    ap.add_argument("--no_display_orientation", action="store_true")
    ap.add_argument("--test_frac", type=float, default=0.2)
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--splits_csv", default=None, help="reaproveita uma divisão existente")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if not (args.labels or args.figo_from_mask or args.figo_from_geometry):
        ap.error("Informe --labels (planilha FIGO), --figo_from_mask ou --figo_from_geometry.")
    if args.figo_from_mask and args.figo_from_geometry:
        ap.error("Use só um entre --figo_from_mask e --figo_from_geometry.")

    out_dir = Path(args.out_dir)
    (out_dir / "slices").mkdir(parents=True, exist_ok=True)

    pairs, warns = find_nifti_pairs(args.root, args.id_regex)
    for w in warns:
        print("AVISO:", w)
    print(f"{len(pairs)} pares imagem/máscara encontrados.")

    labels = load_labels(args.labels, args.id_col, args.figo_col, args.multi_figo) if args.labels else {}

    rows, comp_report, skipped, header_warn = [], [], [], []
    for k, (pid, ip, mp) in enumerate(pairs):
        if args.labels and pid not in labels:
            print(f"[{pid}] sem rótulo FIGO na planilha -> ignorado")
            continue
        try:
            img, msk, zooms, agree = load_pair(ip, mp)
            if not agree:
                header_warn.append(pid)
        except Exception as e:  # noqa: BLE001
            print(f"[{pid}] erro ao ler ({type(e).__name__}: {e}) -> ignorado")
            skipped.append(dict(patient_id=pid, image=str(ip), mask=str(mp), reason=str(e)))
            continue
        if img.shape != msk.shape:
            print(f"[{pid}] formas diferentes img{img.shape} vs mask{msk.shape} -> ignorado")
            skipped.append(dict(patient_id=pid, image=str(ip), mask=str(mp), reason="formas diferentes"))
            continue
        slices, comps = process_volume(img, msk, zooms, args)
        comp_report += [dict(patient_id=pid, **c) for c in comps]
        for s in slices:
            if args.figo_from_geometry:
                figo = cls = s["figo_slice"] or config.NO_MYOMA_CLASS
            else:
                figo = s["figo_slice"] if args.figo_from_mask else labels[pid]
                cls = common.figo_to_class(figo, args.grouping)
            if cls is None:
                continue
            rel = f"slices/{pid}_{s['slice_idx']:03d}.npz"
            np.savez_compressed(out_dir / rel, image=s["image"].astype(np.float16),
                                mask=s["mask"].astype(np.uint8))
            rows.append(dict(path=rel, patient_id=pid, slice_idx=s["slice_idx"], figo_raw=figo,
                             figo_class=cls, myoma_px=s["myoma_px"], source="real"))
        if (k + 1) % 20 == 0:
            print(f"  {k + 1}/{len(pairs)} pacientes processados")

    if header_warn:
        print(f"{len(header_warn)} casos com cabeçalho da máscara diferente do da imagem "
              f"(alinhados pela imagem; confira em previews/): {header_warn}")
        (out_dir / "casos_cabecalho_divergente.txt").write_text("\n".join(header_warn))
    if skipped:
        pd.DataFrame(skipped).to_csv(out_dir / "casos_ignorados.csv", index=False)
        print(f"{len(skipped)} casos ignorados -> {out_dir / 'casos_ignorados.csv'}")
    if comp_report:
        pd.DataFrame(comp_report).to_csv(out_dir / "myoma_components.csv", index=False)
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("Nenhuma fatia gerada — confira caminhos, rótulos e config.RAW_MASK_TO_CHANNEL.")

    # classe do paciente = classe mais frequente entre suas fatias (para estratificar)
    # (fatias sem mioma não contam, a menos que a paciente só tenha fatias sem mioma)
    def _main_class(s):
        c = Counter(x for x in s if x != config.NO_MYOMA_CLASS) or Counter(s)
        return c.most_common(1)[0][0]
    patient_cls = df.groupby("patient_id")["figo_class"].agg(_main_class).to_dict()
    n_pat = Counter(patient_cls.values())
    rare = {c for c, n in n_pat.items() if n < args.min_patients_per_class}
    strat_cls = dict(patient_cls)
    if rare and args.figo_from_geometry:
        # Segmentação: NÃO descartar fatias (inclusive as sem mioma). A classe rara só é
        # juntada à classe mais comum para fins de estratificação da divisão.
        top = n_pat.most_common(1)[0][0]
        print(f"Classes de paciente com < {args.min_patients_per_class} pacientes "
              f"{ {c: n_pat[c] for c in rare} } -> agrupadas com '{top}' só para estratificar")
        strat_cls = {p: (top if c in rare else c) for p, c in patient_cls.items()}
    elif rare:
        print(f"Classes com < {args.min_patients_per_class} pacientes removidas: "
              f"{ {c: n_pat[c] for c in rare} }")
        df = df[~df["figo_class"].isin(rare)]
        patient_cls = {p: c for p, c in patient_cls.items() if c not in rare}
        strat_cls = dict(patient_cls)

    if args.splits_csv:
        sp = pd.read_csv(args.splits_csv, dtype={"patient_id": str})
        split = {common.normalize_id(p): s for p, s in zip(sp["patient_id"], sp["split"])}
    else:
        split = patient_split(strat_cls, args.test_frac, args.val_frac, args.seed)
    df["split"] = df["patient_id"].map(split)
    df = df.dropna(subset=["split"])

    classes = sorted(df["figo_class"].unique())
    df["label_idx"] = df["figo_class"].map({c: i for i, c in enumerate(classes)})
    df.to_csv(out_dir / "metadata.csv", index=False)
    pd.DataFrame([{"patient_id": p, "figo_class": patient_cls.get(p), "split": s}
                  for p, s in split.items()]).to_csv(out_dir / "splits.csv", index=False)

    summary = {
        "classes": classes,
        "grouping": args.grouping,
        "image_size": args.image_size,
        "num_mask_channels": config.NUM_MASK_CHANNELS,
        "mask_channel_names": config.MASK_CHANNEL_NAMES,
        "slices_per_split_class": {s: g["figo_class"].value_counts().to_dict()
                                   for s, g in df.groupby("split")},
        "patients_per_split_class": {s: g.groupby("figo_class")["patient_id"].nunique().to_dict()
                                     for s, g in df.groupby("split")},
        "args": vars(args),
    }
    (out_dir / "classes.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    save_previews(df, out_dir)
    print(json.dumps({k: summary[k] for k in ("classes", "slices_per_split_class",
                                              "patients_per_split_class")}, indent=2, ensure_ascii=False))
    print(f"Pronto. Saída em {out_dir.resolve()}")


if __name__ == "__main__":
    main()

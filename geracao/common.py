"""
Funções utilitárias SEM dependência de PyTorch (podem ser testadas em qualquer máquina).

- normalização de IDs de paciente
- leitura/parsing do tipo FIGO
- redimensionamento 2D com forma de saída exata
- alocação do número de imagens sintéticas por classe (proporcional ou balanceada)
"""
from __future__ import annotations

import math
import re
from typing import Dict, Optional

import numpy as np
from scipy import ndimage

import config


# ---------------------------------------------------------------------------
# IDs de paciente
# ---------------------------------------------------------------------------
def normalize_id(x) -> str:
    """'001' -> '1', 'case_0007' -> 'case_0007' (só remove zeros se for numérico)."""
    s = str(x).strip()
    if s.endswith(".0") and s[:-2].isdigit():  # pandas às vezes lê 7 como 7.0
        s = s[:-2]
    if s.isdigit():
        return s.lstrip("0") or "0"
    return s


def id_from_path(rel_path: str, id_regex: Optional[str] = None) -> str:
    """Extrai o ID do paciente de um caminho relativo.

    Padrão: maior sequência de dígitos no NOME do arquivo (evita pegar o '2' de 'T2').
    Se o nome não tiver dígitos, usa o diretório de primeiro nível.
    Use `id_regex` (com um grupo de captura) para forçar outro comportamento.
    """
    rel_path = rel_path.replace("\\", "/")
    if id_regex:
        m = re.search(id_regex, rel_path)
        if m:
            return normalize_id(m.group(1))
    name = rel_path.split("/")[-1]
    stem = re.sub(r"(?i)\.nii(\.gz)?$", "", name)
    digits = re.findall(r"\d+", stem)
    if digits:
        return normalize_id(max(digits, key=len))
    parts = rel_path.split("/")
    if len(parts) > 1:
        d = re.findall(r"\d+", parts[0])
        return normalize_id(max(d, key=len)) if d else parts[0]
    return stem


# ---------------------------------------------------------------------------
# FIGO
# ---------------------------------------------------------------------------
def parse_figo(raw, multi_policy: str = "first") -> Optional[str]:
    """Converte o valor bruto da planilha num tipo FIGO canônico (string).

    Exemplos:
        3, '3', 'FIGO 3', 'Type 3'  -> '3'
        '2-5', '2–5'                -> '2-5'  (híbrido)
        '2,4' ou '2;4' (vários)     -> '2' (multi_policy='first') ou None ('drop')
        NaN / vazio                 -> None
    """
    if raw is None:
        return None
    if isinstance(raw, float) and math.isnan(raw):
        return None
    s = str(raw).strip()
    if s == "" or s.lower() in {"nan", "none", "na"}:
        return None
    s = s.replace("–", "-").replace("—", "-")
    if s.endswith(".0") and s[:-2].isdigit():
        s = s[:-2]
    # híbrido: "a-b"
    m = re.search(r"(\d)\s*-\s*(\d)", s)
    if m:
        return f"{m.group(1)}-{m.group(2)}"
    nums = re.findall(r"\d", s)
    if not nums:
        return None
    if len(nums) > 1:
        if multi_policy == "drop":
            return None
        return nums[0]
    return nums[0]


def figo_to_class(figo: Optional[str], grouping: str = "none") -> Optional[str]:
    """Aplica o agrupamento de classes escolhido."""
    if figo is None:
        return None
    if grouping == "none":
        return f"FIGO_{figo}"
    if grouping == "clinical":
        if "-" in figo:
            return config.HYBRID_GROUP_NAME
        return config.CLINICAL_GROUPS.get(figo)
    raise ValueError(f"Agrupamento desconhecido: {grouping}")


# ---------------------------------------------------------------------------
# Imagem
# ---------------------------------------------------------------------------
def resize2d(arr: np.ndarray, out_shape, order: int) -> np.ndarray:
    """Redimensiona um array 2D para EXATAMENTE `out_shape`.

    order=1 -> bilinear (imagem); order=0 -> vizinho mais próximo (máscara).
    """
    h, w = arr.shape
    oh, ow = out_shape
    rows = np.linspace(0, h - 1, oh)
    cols = np.linspace(0, w - 1, ow)
    rr, cc = np.meshgrid(rows, cols, indexing="ij")
    out = ndimage.map_coordinates(arr, [rr, cc], order=order, mode="nearest")
    return out.astype(arr.dtype)


def normalize_intensity(vol: np.ndarray, pmin: float, pmax: float) -> np.ndarray:
    """Recorta nos percentis e escala para [-1, 1] (faixa usada pela difusão)."""
    fg = vol[vol > vol.min()]  # ignora o fundo exatamente zero/min
    if fg.size == 0:
        fg = vol.ravel()
    lo, hi = np.percentile(fg, [pmin, pmax])
    vol = np.clip(vol, lo, hi)
    vol = (vol - lo) / max(hi - lo, 1e-6)
    return (vol * 2.0 - 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Alocação de imagens sintéticas por classe
# ---------------------------------------------------------------------------
def _round_preserving_sum(x: np.ndarray, total: int) -> np.ndarray:
    """Arredonda um vetor real para inteiros mantendo a soma = total (maiores restos)."""
    base = np.floor(x).astype(int)
    rest = total - base.sum()
    if rest > 0:
        order = np.argsort(-(x - base))
        base[order[:rest]] += 1
    return base


def allocate_counts(real_counts: Dict[str, int], budget: int, strategy: str) -> Dict[str, int]:
    """Quantas imagens sintéticas gerar por classe, dado um orçamento total.

    - 'proportional': mantém a distribuição original das classes.
    - 'balanced': "water-filling" — completa primeiro as classes minoritárias, de modo
      que (reais + sintéticas) fique o mais uniforme possível entre as classes.

    As duas estratégias são monotônicas no orçamento: se o orçamento cresce, nenhuma
    classe perde imagens. Isso permite que os subconjuntos de 25% ⊂ 50% ⊂ 100% ⊂ 200%
    sejam ANINHADOS, o que reduz a variância da comparação entre proporções.
    """
    classes = sorted(real_counts)
    r = np.array([real_counts[c] for c in classes], dtype=float)
    if budget <= 0:
        return {c: 0 for c in classes}
    if strategy == "proportional":
        x = budget * r / r.sum()
    elif strategy == "balanced":
        # encontra o nível L tal que sum(max(0, L - r_c)) = budget (busca binária)
        lo, hi = r.min(), r.max() + budget
        for _ in range(100):
            mid = (lo + hi) / 2
            if np.maximum(0, mid - r).sum() > budget:
                hi = mid
            else:
                lo = mid
        x = np.maximum(0, lo - r)
        if x.sum() > 0:
            x = x * budget / x.sum()
    else:
        raise ValueError(strategy)
    counts = _round_preserving_sum(x, budget)
    return {c: int(n) for c, n in zip(classes, counts)}

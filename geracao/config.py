"""
Configurações globais do projeto de geração condicionada de RM uterina (UMD).

>>> IMPORTANTE <<<
Os valores de rótulo das máscaras abaixo são uma SUPOSIÇÃO baseada na descrição
do artigo do UMD (parede uterina, cavidade uterina, mioma, cisto de Naboth).
Rode `python inspect_umd.py --root <pasta_do_UMD>` e confira quais valores
realmente aparecem nas máscaras antes de pré-processar.
"""

# ---------------------------------------------------------------------------
# Rótulos das máscaras (valor bruto no NIfTI -> nome da estrutura)
# ---------------------------------------------------------------------------
# Mapeamento "valor bruto na máscara" -> "canal contíguo" usado no modelo.
# Canal 0 é sempre o fundo.
RAW_MASK_TO_CHANNEL = {
    0: 0,  # fundo
    1: 1,  # parede uterina (miométrio)
    2: 2,  # cavidade uterina (endométrio)
    3: 3,  # mioma(s)
    4: 4,  # cisto(s) de Naboth
}
MASK_CHANNEL_NAMES = ["fundo", "parede_uterina", "cavidade_uterina", "mioma", "cisto_naboth"]
NUM_MASK_CHANNELS = len(MASK_CHANNEL_NAMES)

# Canais (já remapeados) que compõem o "útero" -> usados para recortar a ROI
UTERUS_CHANNELS = (1, 2, 3)
# Canal do mioma -> usado para selecionar fatias
MYOMA_CHANNEL = 3

# ---------------------------------------------------------------------------
# Opcional: FIGO codificado NA PRÓPRIA MÁSCARA
# ---------------------------------------------------------------------------
# Se o `inspect_umd.py` mostrar que cada mioma tem um valor diferente na máscara
# conforme o tipo FIGO (ex.: 10 = FIGO 0, 11 = FIGO 1, ...), preencha o dicionário
# abaixo e use `--figo_from_mask` no preprocess.py. Esses valores serão
# convertidos para o canal MYOMA_CHANNEL e o tipo FIGO da fatia será o do mioma
# de maior área naquela fatia.
FIGO_MASK_VALUES = {
    # valor_bruto: "tipo FIGO como string"
    # 10: "0", 11: "1", 12: "2", ...
}

# ---------------------------------------------------------------------------
# Agrupamento das classes FIGO
# ---------------------------------------------------------------------------
# Com 300 pacientes e 9 tipos (+ híbridos), algumas classes terão pouquíssimos
# exemplos. O agrupamento "clinical" junta os tipos por localização:
CLINICAL_GROUPS = {
    "0": "submucoso", "1": "submucoso", "2": "submucoso",
    "3": "intramural", "4": "intramural",
    "5": "subseroso", "6": "subseroso", "7": "subseroso",
    "8": "outro",
}
HYBRID_GROUP_NAME = "hibrido"  # ex.: "2-5" (transmural)

# ---------------------------------------------------------------------------
# Classes GEOMÉTRICAS (quando não há rótulo FIGO disponível)
# ---------------------------------------------------------------------------
# O UMD público não traz o tipo FIGO de cada caso. Com `--figo_from_geometry`, cada
# mioma (componente conexo 3D) é classificado pela sua relação com a cavidade uterina
# e com o contorno externo do útero, que é exatamente o critério do sistema FIGO:
#   toca a cavidade e não o contorno externo -> "endometrial_0a3"  (~ FIGO 0, 1, 2 e 3)
#   não toca nenhum dos dois                  -> "intramural_4"     (~ FIGO 4)
#   toca o contorno externo e não a cavidade  -> "subseroso_5a7"    (~ FIGO 5, 6 e 7)
#   toca os dois                              -> "transmural"       (~ híbrido 2-5)
# FIGO 8 (cervical/parasita) e a separação fina entre tipos vizinhos (ex.: 2 vs 3)
# NÃO são recuperáveis só pela máscara -> limitação a declarar no relatório.
GEOMETRY_CLASSES = {1: "endometrial_0a3", 2: "intramural_4", 3: "subseroso_5a7", 4: "transmural"}
GEOMETRY_CONTACT_PX = 2
NO_MYOMA_CLASS = "sem_mioma"  # fatias de útero sem mioma (com --slice_mode uterus)   # dilatação (px no plano) para considerar "contato"

# ---------------------------------------------------------------------------
# Valores padrão de pré-processamento
# ---------------------------------------------------------------------------
DEFAULT_IMAGE_SIZE = 128        # lado da imagem 2D final (px)
DEFAULT_ROI_MARGIN = 0.15       # margem relativa ao redor do útero
DEFAULT_MIN_MYOMA_PIXELS = 30   # px de mioma (na fatia final) para manter a fatia
DEFAULT_CLIP_PERCENTILES = (0.5, 99.5)

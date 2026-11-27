# Geração de RM uterina sintética para segmentação de miomas (UMD)

Projeto final de Deep Learning (FGV, 2026.2).


[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lisaniaSoares/UterineDeepLaerning/blob/main/notebooks/geracao_colab.ipynb)

**Pergunta:** imagens sintéticas de RM, geradas por um modelo de difusão condicionado a
máscaras anatômicas, melhoram um modelo de segmentação treinado com poucos dados?

- **Parte generativa** (`geracao/`): modelo de difusão (DDPM, U-Net condicional) que gera
  uma fatia de RM T2 sagital a partir de uma máscara (parede, cavidade, mioma, cisto de Naboth).
  Cada imagem sintética já vem com o seu rótulo, que é a própria máscara usada na geração.
- **Parte de segmentação** (`segmentacao/`): treina o segmentador com dados reais (baseline) e
  com reais + 25/50/100/200 % de sintéticas, sempre avaliando no mesmo teste real.

## Estrutura

```
.
├── README.md
├── requirements.txt
├── geracao/                         # pré-processamento, difusão, geração e avaliação
│   ├── config.py                    # rótulos das máscaras e classes geométricas
│   ├── common.py                    # funções auxiliares sem PyTorch
│   ├── inspect_umd.py               # inspeção do dataset baixado
│   ├── checar_nifti.py              # diagnóstico de arquivos NIfTI fora do padrão
│   ├── preprocess.py                # NIfTI 3D -> fatias 2D 128x128 + divisão por paciente
│   ├── ver_caso.py                  # conferência visual imagem + máscara
│   ├── dataset.py                   # Dataset PyTorch e aumentos geométricos
│   ├── model.py                     # U-Net condicional
│   ├── diffusion.py                 # processo de difusão e amostrador DDIM
│   ├── train_diffusion.py           # treino
│   ├── sweep_sampling.py            # comparação de configurações de amostragem
│   ├── generate.py                  # geração do conjunto sintético (25/50/100/200 %)
│   ├── evaluate_generation.py       # FID, KID, LPIPS e filtro de memorização
│   └── make_hybrid_manifest.py      # manifestos reais + sintéticas para a segmentação
├── segmentacao/
│   ├── results/                     # pasta com os resultados dos modelos treinados
│   |   ├── attention_unet2d/
│   |   ├── attention_unet_real_synthetic/
│   |   └── unet2d/
│   ├── src/                         # pasta com os arquivos para geração dos resultados de segmentação
│   |   ├── generate_binary_mask.py  # geração das máscaras binárias dos leiomiomas
│   |   ├── train_att_unet.py        # treino Attention Unet com dados reais
│   |   ├── train_att_unet_misto.py  # treino Attention Unet com dados reais + sintéticos
│   |   └── train_unet.py            # treino Unet com dados reais
├── notebooks/
│   └── geracao_colab.ipynb          # roteiro executado no Google Colab (GPU T4)
├── resultados/                      # métricas e figuras pequenas (json, csv, png)
└── relatorio/                       # relatório final (LaTeX)
```

Dados, pesos e imagens geradas **não** estão no repositório (ver `.gitignore`). Os pesos
treinados estão em: `<https://drive.google.com/file/d/106od1bkbRLDI9hzsXZpVVKfnOnlmZNZX/view?usp=sharing>`.

## Dados

UMD — *Uterine Myoma MRI Dataset* (Pan et al., *Scientific Data*, 2024,
doi:10.1038/s41597-024-03170-x), 300 pacientes, T2 sagital, máscaras com parede (1),
cavidade (2), mioma (3) e cisto de Naboth (4). Download (4,4 GB, CC BY 4.0):
https://doi.org/10.6084/m9.figshare.23541312

Problemas encontrados no download e como foram tratados:
- 33 casos têm a máscara com nome `_seq` (em vez de `_seg`), salva sem compactação e sem a
  orientação correta no cabeçalho -> a máscara é reorientada pela orientação da imagem.
- o arquivo do caso 037 tem extensão `.nii.gz` sem estar compactado -> lido pelo conteúdo.
- o dataset público não traz o tipo FIGO por caso -> classes geométricas derivadas da
  máscara, usadas só para estratificar a divisão e balancear a geração.

## Como reproduzir

## Geração das imagens sintéticas 

### 1. Pré-processamento (no computador, não precisa de GPU)

```bash
pip install -r requirements.txt
cd geracao
python inspect_umd.py --root ../UMD --n 5
python preprocess.py --root ../UMD --figo_from_geometry --id_regex "UMD_\d+_(\d+)" \
    --slice_mode uterus --out_dir ../data_umd
python ver_caso.py --data_dir ../data_umd --patient 1 45 46
```

Saída: 3.857 fatias de 300 pacientes, divididas por paciente em treino / validação / teste
(`data_umd/splits.csv`, semente 42).

### 2. Treino, geração e avaliação (Google Colab, GPU T4)

Abra `notebooks/geracao_colab.ipynb` pelo botão no topo e siga as células. Resumo dos
comandos usados:

```bash
# treino (passos 0–8.000 com EMA 0,9995; retomado de 8.000 a 20.000 com EMA 0,999)
python train_diffusion.py --data_dir DATA --out_dir RUNS --mask_only --balanced --augment \
    --max_steps 20000 --ema_decay 0.999 --resume RUNS/last.pt

# escolha da amostragem
python sweep_sampling.py --data_dir DATA --ckpt RUNS/last.pt

# geração
python generate.py --ckpt RUNS/last.pt --data_dir DATA --out_dir SYNTH \
    --ratios 0.25 0.5 1 2 --strategy balanced --elastic \
    --guidance 1.0 --t_start 950 --eta 1.0 --steps 100

# filtro de memorização + manifestos para a segmentação
python evaluate_generation.py --data_dir DATA --synth_dir SYNTH --out EVAL --drop_memorized
python make_hybrid_manifest.py --data_dir DATA --synth_dir SYNTH
```

### Resultados da geração

| Métrica (pool sintético × treino real) | Valor |
|---|---|
| FID global | 33,4 |
| KID global | 0,020 ± 0,002 |
| Amostras marcadas como memorizadas | 0 de 5.448 |

## Segmentação dos leiomiomas
Para executar os experimentos de segmentação, acesse a pasta `segmentacao/` e instale as dependências necessárias utilizando o arquivo `requirements.txt`. Em seguida, execute os scripts disponíveis em `segmentacao/src/`, de acordo com o modelo desejado.

O script `generate_binary_mask.py` é responsável pela geração das máscaras binárias dos leiomiomas, por isso deve ser rodado primeiro. Após essa etapa, os modelos podem ser treinados individualmente:

- `train_unet.py`: treinamento da U-Net com imagens reais;
- `train_att_unet.py`: treinamento da Attention U-Net com imagens reais;
- `train_att_unet_misto.py`: treinamento da Attention U-Net com imagens reais e sintéticas, em proporções iguais.

Caso deseje, é possivel alterar a proporção de imagens sintéticas utilizadas no teste acessando o arquivo train_att_unet_misto.py e modificando o parâmetro SYNTHETIC_PERCENTAGE. 

Os resultados dos treinamentos e das avaliações são armazenados em `segmentacao/results/`, separados por arquitetura.

### Resultados da segmentação

| Métrica | U-Net (reais) | Attention U-Net (reais) | Attention U-Net (reais + sintéticas) |
|---|---:|---:|---:|
| Dice validação (máximo) | 0,6500 | 0,6632 | 0,7525 |
| Dice médio teste | 0,3158 | 0,3580 | 0,3100 |
| IoU médio teste | 0,2340 | 0,2731 | 0,2297 |

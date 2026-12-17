# Tema 1 — Embeddings, Transformers e Fine-Tuning na Classificação de Imagens de Satélite EuroSAT

Projeto da **Terceira Unidade** da disciplina de **Inteligência Artificial** (UFRN / CT / DCA — Prof. Dr. Marcelo A. C. Fernandes).

---

## Integrantes do Grupo

| Integrante | Matrícula | Principais Contribuições |
| :--- | :--- | :--- |
| **Jorge Marinheiro da Silva Filho** | `20240026831` | Desenvolvimento inicial do notebook (Colab), preparação dos dados, split estratificado, extração de embeddings e Etapa 1 |
| **Eduardo Murilo Pinto Taborda** | `20220057376` | Fine-tuning parcial (Etapa 2), checkpoints, reextração e organização do repositório |
| **Jose Renato de Araujo Ribeiro** | `20260073409` | Consolidação de métricas, curvas ROC, explicabilidade LIME e matrizes de confusão |
| **Pedro Batista de Oliveira Silva** | `20260073300` | Redação e revisão do relatório técnico, diagramas e apresentação em vídeo |

---

## Links da Entrega

- **Repositório GitHub:** `https://github.com/empt4/eurosat-embeddings-finetuning`
- **Relatório Técnico (PDF):** [`relatorio_eurosat-embeddings-finetuning.pdf`](relatorio_eurosat-embeddings-finetuning.pdf)
- **Notebook Experimental (Colab):** [`notebooks/IA_U3.ipynb`](notebooks/IA_U3.ipynb) ([Abrir no Google Colab](https://colab.research.google.com/drive/1QthLfljQOp6oLFmwRjjlWzX1d4_N_FYv?usp=sharing))
- **Apresentação em Vídeo:** [Google Drive](https://drive.google.com/file/d/1W5ryx37YU9KYZcc0KwLYudeRQXxIaog8/view?usp=sharing)

---

## Visão Geral dos Experimentos

O estudo investiga representações vetoriais (*embeddings*) extraídas de duas arquiteturas pré-treinadas no ImageNet com vieses indutivos contrastantes — **ViT-B/16** (768 dimensões, autoatenção global) e **ResNet-50** (2048 dimensões, convoluções locais) — na classificação de uso e cobertura do solo (LULC) sobre a base pública **EuroSAT RGB** (27.000 imagens Sentinel-2 de 64×64 pixels em 10 classes), particionada de forma estratificada em **70% treino (18.900) / 15% validação (4.050) / 15% teste (4.050)** com `SEED=42` em GPU NVIDIA Tesla T4:

- **Etapa 1 — Feature Extraction (Backbones Congelados):** comparação entre sonda linear (`LogisticRegression` com `StandardScaler` e grid de `C` na validação) e sonda não linear (`MLP` com 256 unidades, `BatchNorm1d`, `GELU` e `Dropout=0.3`).
- **Etapa 2 — Fine-Tuning Parcial + Reextração:** descongelamento dos blocos finais (`encoder.layers[-1] + encoder.ln` no ViT-B/16 [8,27%]; `layer4` na ResNet-50 [63,69%]) com `AdamW` (LR diferencial `1e-4` / `1e-3`) e `CosineAnnealingLR` por 6 épocas, avaliando a cabeça nativa e reextraindo os *embeddings* pós-ajuste para nova Regressão Logística.
- **Avaliação e XAI:** Acurácia, F1-Score Macro, ROC-AUC OvR, 8 matrizes de confusão e explicabilidade local via **LIME** em 4 amostras representativas do teste (2 acertos e 2 erros de alta confiança).

### Resultados Consolidados no Conjunto de Teste ($n = 4.050$)

| Modelo | Backbone | Adaptação | Classificador | Test Acc | Test F1-Macro | ROC-AUC OvR | Erros (/4050) |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `vit_b_16_partial_ft_logreg` | ViT-B/16 | `partial_ft` | `logreg` | **0,9768** | **0,9759** | 0,99951 | **94** |
| `vit_b_16_partial_ft_native` | ViT-B/16 | `partial_ft` | `native_head` | 0,9763 | 0,9753 | 0,99956 | 96 |
| `resnet50_partial_ft_native` | ResNet-50 | `partial_ft` | `native_head` | 0,9763 | 0,9753 | **0,99959** | 96 |
| `resnet50_partial_ft_logreg` | ResNet-50 | `partial_ft` | `logreg` | 0,9763 | 0,9753 | 0,99947 | 96 |
| `vit_b_16_frozen_logreg` | ViT-B/16 | `frozen` | `logreg` | 0,9689 | 0,9675 | 0,99915 | 126 |
| `vit_b_16_frozen_mlp` | ViT-B/16 | `frozen` | `mlp` | 0,9689 | 0,9674 | 0,99895 | 126 |
| `resnet50_frozen_logreg` | ResNet-50 | `frozen` | `logreg` | 0,9654 | 0,9640 | 0,99881 | 140 |
| `resnet50_frozen_mlp` | ResNet-50 | `frozen` | `mlp` | 0,9602 | 0,9586 | 0,99877 | 161 |

---

## Estrutura do Repositório

```text
eurosat-embeddings-finetuning/
├── .gitignore
├── README.md
├── requirements.txt
├── relatorio_eurosat-embeddings-finetuning.tex # Código-fonte LaTeX do relatório técnico
├── relatorio_eurosat-embeddings-finetuning.pdf # PDF compilado (15 páginas)
├── figures/                                  # 12 figuras PNG (matrizes de confusão, ROC, LIME)
├── notebooks/
│   └── IA_U3.ipynb                           # Notebook completo executado no Google Colab (GPU T4)
└── results/
    ├── metrics/
    │   ├── final_comparison_all_models.csv   # Tabela consolidada (Etapa 1 + Etapa 2)
    │   ├── stage1_frozen_probes.csv          # Resultados dos backbones congelados
    │   └── stage2_finetuning_results.csv     # Resultados do fine-tuning parcial
    └── splits/
        ├── class_names.json                  # Nomes das 10 classes do EuroSAT
        └── eurosat_split_70_15_15.npz        # Índices estratificados (SEED=42)
```

> **Nota sobre arquivos pesados:** Checkpoints (`.pt`, até 343 MB) e matrizes de *embeddings* (`.npz`, ~80 MB) são ignorados via `.gitignore` para manter o repositório leve. Todos podem ser regenerados executando [`notebooks/IA_U3.ipynb`](notebooks/IA_U3.ipynb).

---

## Como Reproduzir

### 1. Executar os Experimentos no Google Colab
1. Abra [`notebooks/IA_U3.ipynb`](notebooks/IA_U3.ipynb) no [**Google Colab**](https://colab.research.google.com/drive/1QthLfljQOp6oLFmwRjjlWzX1d4_N_FYv?usp=sharing).
2. Ative a aceleração por hardware: **Ambiente de execução → Alterar tipo de ambiente de execução → GPU T4**.
3. Execute as células em ordem (o bloco `#Reexecução:` deve ser ignorado em uma execução contínua; foi usado apenas para retomar uma sessão após desconexão).
4. Para execução local em ambiente Python, instale as dependências com:
   ```bash
   pip install -r requirements.txt
   ```

### 2. Compilar o Relatório LaTeX
- **No Overleaf:** compacte `relatorio_eurosat-embeddings-finetuning.tex` e a pasta `figures/` (mantendo a estrutura) e faça upload como novo projeto.
- **Localmente (`pdflatex` na raiz do repositório):**
  ```powershell
  pdflatex -interaction=nonstopmode -halt-on-error relatorio_eurosat-embeddings-finetuning.tex
  pdflatex -interaction=nonstopmode -halt-on-error relatorio_eurosat-embeddings-finetuning.tex
  ```

# AffinePNN para Busca de Pares de Bósons de Higgs ($HH \to b\bar{b}\tau^+\tau^-$)

Projeto de pesquisa de Mestrado em Física de Altas Energias (IF-UERJ / Colaboração CMS) que implementa uma **Rede Neural Parametrizada Afim (`AffinePNN`)** para aprimorar a identificação de eventos de produção de pares de bósons de Higgs no LHC.

---

## Visão Geral

### O Problema Físico
Medir como o bóson de Higgs interage consigo mesmo — quantificado pelo modificador de autoacoplamento trilinear $\kappa_\lambda$ — é um dos principais objetivos da física de partículas no LHC. Na produção não-ressonante de pares de Higgs ($HH \to b\bar{b}\tau^+\tau^-$ via fusão de glúons), a interferência quântica entre os diagramas de produção altera fortemente a cinemática dos eventos (como a massa invariante do sistema $HH$ e o momento transversal das partículas) conforme $\kappa_\lambda$ varia.

Isso cria um desafio direto para algoritmos de *Machine Learning*:
* Uma **rede neural única não-parametrizada** precisa buscar um compromisso entre regimes cinemáticos muito diferentes, perdendo sensibilidade em cenários específicos.
* Treinar **redes separadas para cada valor de $\kappa_\lambda$** aumenta o custo computacional e não permite interpolar suavemente para hipóteses intermediárias não vistas no treino.

### A Solução: `AffinePNN`
Inspirado em **Anzalone, Diotalevi & Bonacorsi ([arXiv:2202.00424](https://arxiv.org/abs/2202.00424))**, este projeto estende a rede neural utilizada como referência na análise com camadas de **condicionamento afim**.

Em vez de apenas concatenar $\kappa_\lambda$ junto às variáveis de entrada, cada camada oculta modula dinamicamente suas ativações intermediárias com fatores de escala e deslocamento aprendidos em função do parâmetro físico:

$$\mathbf{z}^{(l)} = \mathbf{h}^{(l)} \odot \mathbf{s}_l(\kappa_\lambda) + \mathbf{b}_l(\kappa_\lambda)$$

Com um acréscimo mínimo de parâmetros, uma única rede consegue adaptar sua fronteira de decisão para diferentes regimes de $\kappa_\lambda$ e generalizar de forma contínua ao longo do espaço de parâmetros.

---

## Estrutura do Projeto

```text
├── configs/
│   ├── default.yaml                # Arquivo principal de configuração central
│   ├── features.yaml               # 49 features contínuas + 7 categóricas (Tabela 29 da AN-25-103)
│   ├── affine.yaml                 # Arquitetura AffinePNN (LBN + DenseNet + AffineConditioning)
│   ├── dnn_an.yaml                 # Baseline DNN da AN-25-103 (Single-NN sem κ_λ)
│   ├── pnn_concat.yaml             # Baseline PNN clássica (κ_λ concatenado na entrada)
│   └── training.yaml               # Caminhos, eras, quotas (AN 5.3.5), treino (AN 5.3.6), SingleDNN e 5-fold CV
├── condor/
│   ├── README_condor.md            # Guia passo-a-passo de submissão no CERN lxplus + EOS + GPU
│   ├── run_job.sh                  # Wrapper bash para os worker nodes do HTCondor
│   ├── train_both.sub              # Submete treino completo (AffinePNN + DNN_AN) em 1 GPU
│   ├── train_single.sub            # Submete cada arquitetura em GPUs separadas em paralelo
│   └── sanity_studies.sub          # Job array paralelo para estudo estatístico de múltiplas seeds
├── data/
│   └── README.md                   # Formato dos Parquets no EOS, colunas e premissas físicas de pesos
├── notebooks/
│   ├── 01_parquet_analysis.ipynb       # Leitura dos Parquets, eras, reescala de pesos NLO, ESS e duplicatas
│   ├── 02_feature_analysis.ipynb       # Análise das 56 features, pré-processamento, LBN 4-vetores e m_HH vs κ_λ
│   ├── 03_training.ipynb               # Treinamento interativo (padrão, SingleDNN por κ_λ e 5-fold CV)
│   ├── 04_validation_diagnostics.ipynb # Validação profunda, Fig. 50 AN, KS, caudas CE/BN/LBN, matriz κ e sculpting
│   └── 05_results_and_plots.ipynb      # AffinePNN pura + AffinePNN vs DNN_AN vs SingleDNN (estilo CMS) + Export ONNX
├── outputs/
│   ├── checkpoints/                # Modelos (.keras), normalização (.csv), encoders (.json) e históricos
│   ├── cv/                         # Validação cruzada 5-fold (fold_0..4/ + cv_summary/ com média ± std e OOF)
│   ├── exported_models/            # Pacotes completos (ONNX, ONNX End-to-End, SavedModel, .keras, .h5, .npz, SHA256)
│   ├── logs/                       # Logs de execução e logs .out/.err/.log do HTCondor
│   ├── metrics/                    # Tabelas CSV de métricas, comparações, rendimentos e diagnósticos
│   ├── plots/                      # Figuras CMS em PNG (300 DPI) e PDF (affine_pure/, comparison/, all_kappas/, cv_oof/)
│   └── predictions/                # Arquivos Parquet / NPZ de scores inferidos
├── scripts/
│   ├── train.py                    # CLI de treinamento (padrão, --single-kappa-dnns, --kfold, --fold, --aggregate-only)
│   ├── evaluate.py                 # CLI de avaliação, diagnósticos e geração completa de plots
│   ├── export_model.py             # CLI para empacotar checkpoints existentes em ONNX/SavedModel/NPZ
│   ├── inference.py                # CLI de inferência (suporta Keras ou --use-onnx via ONNX Runtime)
│   ├── sanity_studies.py           # CLI de testes pesados (random-label, interpolação e seeds)
│   └── generate_synthetic_data.py  # Gerador de Parquets sintéticos para testes fora do EOS
├── src/
│   ├── data/                       # parquet_dataset.py, preprocessing.py (incl. k-fold 3/1/1), weights.py, sampler.py, synthetic.py
│   ├── models/                     # affine_layers.py, embeddings.py, affine_dnn.py, export.py
│   ├── training/                   # callbacks.py, cross_validation.py, diagnostics.py, losses.py, train.py
│   ├── evaluation/                 # roc.py, significance.py, score_distributions.py, kappa_scan.py, evaluate.py, plotting.py, performance_plots.py, all_kappas_plots.py
│   └── utils/                      # config.py, logging_utils.py, paths.py, seed.py, style.py (estilo CMS + Okabe-Ito)
├── pyproject.toml                  # Metadados do pacote e entrypoints CLI (hh-train, hh-evaluate, etc.)
├── requirements.txt                # Dependências Python (TensorFlow, ONNX, mplhep, matplotlib, etc.)
└── README.md                       # Documentação principal do projeto
```

---

## Instalação Rápida

```bash
pip install -r requirements.txt
pip install -e .
```

No **CERN `lxplus` / SWAN**, você também pode usar diretamente a pilha CUDA do CVMFS (`LCG_106_cuda`) conforme detalhado em [`condor/README_condor.md`](condor/README_condor.md).

---

## Como Executar

### 1. Via CERN HTCondor (Treino em lote em GPU)

```bash
chmod +x condor/run_job.sh
mkdir -p outputs/logs
condor_submit condor/train_both.sub
```

Consulte [`condor/README_condor.md`](condor/README_condor.md) para instruções completas de pré-checagem, paralelização por modelo/seed e leitura no EOS.

### 2. Via Linha de Comando (Terminal / `lxplus-gpu` / Smoke-Test Local)

```bash
# Treinar AffinePNN e DNN_AN usando a configuração padrão:
python scripts/train.py --config configs/default.yaml

# Treinar também 1 SingleDNN especialista para cada κ_λ:
python scripts/train.py --models affine dnn_an --single-kappa-dnns

# Treinar com Validação Cruzada 5-Fold (3/1/1) e SingleDNNs:
python scripts/train.py --models affine dnn_an --single-kappa-dnns --kfold

# Rodar 1 fold por job em paralelo e agregar ao final:
python scripts/train.py --models affine dnn_an --single-kappa-dnns --kfold --fold 0 --no-aggregate
python scripts/train.py --aggregate-only

# Avaliar os checkpoints salvos na validação com diagnósticos e varredura em κ_λ:
python scripts/evaluate.py --config configs/default.yaml --diagnostics --kappa-scan

# Avaliação FINAL congelada no conjunto de teste (uma única vez!):
python scripts/evaluate.py --split test --unlock-test

# Smoke-test local completo (sem precisar do EOS):
python scripts/train.py --synthetic --epochs 2 --steps-per-epoch 10
```

### 3. Via Jupyter Notebooks (SWAN ou Local)

Os 5 notebooks em `notebooks/` são modulares e importam todo o código de `src/` e `configs/`:
- Você pode analisar os dados em **`01_parquet_analysis.ipynb`** e **`02_feature_analysis.ipynb`**.
- Treinar pelo **Condor** *ou* diretamente pelo **`03_training.ipynb`** (ambos salvam os mesmos artefatos em `outputs/checkpoints/`).
- Validar a saúde da rede em **`04_validation_diagnostics.ipynb`** e gerar todas as tabelas e figuras finais em **`05_results_and_plots.ipynb`**.

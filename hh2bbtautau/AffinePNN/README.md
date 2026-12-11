# AffinePNN: Busca de Pares de Bósons de Higgs ($HH \to b\bar{b}\tau^+\tau^-$)

Projeto de pesquisa de Mestrado em Física de Altas Energias, desenvolvido no Instituto de Física da UERJ, em colaboração com o experimento CMS.

---

## Sobre o projeto

Este projeto investiga o uso de redes neurais parametrizadas na busca pela produção de pares de bósons de Higgs no LHC, considerando o canal de decaimento $HH \to b\bar{b}\tau^+\tau^-$. O trabalho tem como foco a implementação de uma rede denominada `AffinePNN`, que incorpora mecanismos de condicionamento afim para lidar com diferentes valores do acoplamento trilinear do bóson de Higgs, representado por $\kappa_\lambda$.

A medida desse acoplamento é importante para testar a estrutura do potencial de Higgs e estudar a interação do bóson consigo mesmo.

## Motivação física

Na produção não ressonante de pares de bósons de Higgs por fusão de glúons, a seção de choque depende diretamente do valor de $\kappa_\lambda$. A interferência entre as contribuições dos diagramas de produção faz com que as distribuições cinemáticas dos eventos mudem conforme esse parâmetro varia.

Essas diferenças aparecem em observáveis como a massa invariante do sistema de dois bósons de Higgs ($m_{HH}$) e as distribuições de momento transversal das partículas no estado final.

Para a análise, isso representa uma dificuldade para classificadores convencionais. Uma rede treinada sem informação sobre $\kappa_\lambda$ precisa aprender a separar sinal e fundo considerando diferentes configurações cinemáticas ao mesmo tempo. Já a utilização de uma rede independente para cada hipótese exige vários treinamentos e não oferece, por si só, uma descrição do comportamento entre os pontos considerados.

## Implementação da AffinePNN

A implementação parte da arquitetura de rede neural parametrizada apresentada por Anzalone, Diotalevi e Bonacorsi ([arXiv:2202.00424](https://arxiv.org/abs/2202.00424)). A proposta é incorporar transformações afins às camadas ocultas, permitindo que suas ativações dependam explicitamente do valor de $\kappa_\lambda$.

Em cada camada, a saída é modificada por uma operação de escala e deslocamento:

$$
\mathbf{z}^{(l)} =
\mathbf{h}^{(l)} \odot
\mathbf{s}_l(\kappa_\lambda)
+
\mathbf{b}_l(\kappa_\lambda)
$$

Nessa expressão, $\mathbf{h}^{(l)}$ representa as ativações da camada, enquanto $\mathbf{s}_l$ e $\mathbf{b}_l$ são funções parametrizadas do acoplamento trilinear. O operador $\odot$ indica o produto elemento a elemento.

Dessa maneira, o valor de $\kappa_\lambda$ participa do processamento interno da rede, modificando as ativações ao longo das camadas ocultas. A intenção é permitir que um mesmo modelo se adapte às diferentes distribuições cinemáticas associadas às hipóteses físicas estudadas.

O trabalho investiga se esse condicionamento pode melhorar a discriminação entre eventos de sinal e fundo sem a necessidade de treinar uma rede independente para cada valor do acoplamento. Também será avaliada a capacidade do modelo de descrever hipóteses intermediárias às utilizadas durante o treinamento.

## Objetivo

Implementar e avaliar a arquitetura `AffinePNN` no contexto da análise $HH \to b\bar{b}\tau^+\tau^-$, comparando seu desempenho com abordagens de redes neurais não parametrizadas e estudando sua resposta à variação de $\kappa_\lambda$.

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

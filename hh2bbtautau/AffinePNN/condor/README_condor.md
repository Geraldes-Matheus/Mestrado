# Guia de Execução no CERN HTCondor (`lxplus` + `AFS` + `EOS` + `CVMFS`)

Infraestrutura completa para executar treinamento principal, validação cruzada 5-fold com `SingleDNN`s por $\kappa_\lambda$ via **DAGMan**, *preflight check* em worker node real e estudos de estabilidade por *seed* no cluster HTCondor do CERN.

---

## 1. Organização de Caminhos (AFS vs EOS)

- **Código-fonte e submissão (`PROJECT_DIR`, preferencialmente em AFS):**
  - Scripts, configs e arquivos `.sub`/`.dag` ficam em `PROJECT_DIR`.
  - Os **logs do HTCondor** (`output`, `error`, `log`) são gravados em `$(PROJECT_DIR)/outputs/logs/` (acessível diretamente ao *schedd*, sem depender de suporte a logs no EOS).
- **Dados de entrada (EOS):**
  - `/eos/user/m/mgeralde/Analysis_hh2bbtautau/PNN/processed_data/parquet`
- **Outputs científicos (EOS):**
  - `/eos/user/m/mgeralde/SWAN_projects/Mestrado/hh2bbtautau/AffinePNN_v2/outputs/`
    - `preflight/` — relatórios JSON do *preflight check*
    - `main_training/` — treino principal (`AffinePNN` + `DNN_AN`)
    - `main_training_single/<modelo>/` — treino paralelo por arquitetura
    - `kfold_single_dnns/fold_0..4/` + `cv_summary/` — 5-fold CV + `SingleDNN`s + agregação OOF
    - `sanity_studies/seed_101..105/` — estudos de estabilidade por seed

---

## 2. Preparação do Ambiente e Kerberos no `lxplus`

```bash
ssh <seu_usuario>@lxplus.cern.ch
cd /caminho/em/afs/para/hh2bbtautau/AffinePNN

# 1. Carregar LCG_106_cuda PRIMEIRO e criar virtualenv sobre ele
source /cvmfs/sft.cern.ch/lcg/views/LCG_106_cuda/x86_64-el9-gcc11-opt/setup.sh
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install -e .

# 2. Garantir permissao de execucao e diretorio de logs do HTCondor
chmod +x condor/run_job.sh
mkdir -p outputs/logs

# 3. Renovar credencial Kerberos (necessaria para acessar EOS nos workers via +SendCredential = True)
kinit
klist
```

> **Importante:** `condor/run_job.sh` sempre carrega `LCG_106_cuda` **antes** de ativar `.venv`, garantindo compatibilidade de CUDA/cuDNN e bibliotecas CVMFS.

---

## 3. Verificação de HTCondor e Pool de GPUs (>= 15 GB VRAM)

Antes de submeter, confirme a versão do HTCondor e os atributos de memória de GPU anunciados pelo pool do CERN:

```bash
condor_version
condor_status -constraint 'TotalGPUs > 0' -af Machine GPUs_DeviceName GPUs_GlobalMemoryMb CUDAGlobalMemoryMb | head -n 20
```

Todos os `.sub` com GPU solicitam explicitamente:

```condor
request_gpus        = 1
gpus_minimum_memory = 15GB
request_cpus        = 4
request_memory      = 32GB
```

> **Nota sobre `gpus_minimum_memory`:** suportado a partir do HTCondor 9.x/10.x/23.x. Caso o *schedd* utilizado não aceite `gpus_minimum_memory = 15GB`, substitua-o por:
> ```condor
> requirements = (GPUs_GlobalMemoryMb >= 15360)
> ```

---

## 4. Preflight Check (Obrigatório antes de treinos longos)

Valida dentro de um worker node real: Python, LCG/CVMFS, `.venv`, TensorFlow, CUDA/cuDNN, operação `matmul` real na GPU, VRAM $\ge 15\text{ GB}$, NumPy, Pandas, Scikit-learn, PyArrow, ONNX, ONNX Runtime, `tf2onnx`, `mplhep`, Kerberos, leitura real de Parquet no EOS e escrita/remoção no diretório de outputs.

```bash
condor_submit condor/preflight.sub
```

Verifique no log `.out` e no relatório JSON gerado em `outputs/preflight/preflight_report_*.json` que `status == "PASSED"` antes de submeter os treinamentos longos.

---

## 5. Treinamento Principal (`AffinePNN` + `DNN_AN`)

```bash
condor_submit condor/train_both.sub
```

Salva em `/eos/user/m/mgeralde/SWAN_projects/Mestrado/hh2bbtautau/AffinePNN_v2/outputs/main_training`.

*(Opcional — 1 arquitetura por GPU em diretórios isolados):*

```bash
condor_submit condor/train_single.sub
```

---

## 6. Cross-Validation 5-Fold + SingleDNNs via DAGMan

Executa os 5 folds em paralelo (cada fold treina os 6 modelos: `AffinePNN`, `DNN_AN`, `SingleDNN_kl0`, `SingleDNN_kl1`, `SingleDNN_kl2p45`, `SingleDNN_kl5`) e executa a agregação (sem GPU) **somente após os 5 folds terminarem com sucesso**:

```bash
condor_submit_dag condor/kfold_single_dnns.dag
```

- Os nós `FOLD_0`..`FOLD_4` usam `condor/train_kfold_fold_node.sub` com `--no-aggregate` e gravam isoladamente em `outputs/kfold_single_dnns/cv/fold_0/`..`fold_4/`.
- O nó `AGGREGATE` usa `condor/aggregate_kfold.sub` (`request_gpus = 0`, `--no-gpu`, `--aggregate-only --require-all-folds`) e só inicia quando `PARENT FOLD_0 FOLD_1 FOLD_2 FOLD_3 FOLD_4 CHILD AGGREGATE` é satisfeito.
- Caso algum fold falhe, `AGGREGATE` **não** roda e nenhuma agregação parcial é gerada.

---

## 7. Estudos de Estabilidade por Seed (`101..105`)

Submete 5 jobs paralelos, cada um em seu próprio diretório (`outputs/sanity_studies/seed_101/`..`seed_105/`):

```bash
condor_submit condor/sanity_studies.sub
```

---

## 8. Monitoramento e Recuperação de Falhas

```bash
# Acompanhar jobs ativos
condor_q
condor_q -nobatch

# Ver historico recente
condor_history <seu_usuario> -limit 20

# Acompanhar stdout em tempo real
condor_tail -f <ClusterId>.0

# Remover job em caso de erro
condor_rm <ClusterId>
```

### Recuperar apenas um fold que falhou
1. Identifique o fold com erro nos logs `outputs/logs/condor_kfold_fold*.err`.
2. Reexecute apenas esse fold (ex.: fold 2):
   ```bash
   condor_submit condor/train_kfold_fold_node.sub FOLD_ID=2
   ```
3. Se submetido via DAGMan, o próprio HTCondor gera um *Rescue DAG* (`condor/kfold_single_dnns.dag.rescue001`): basta rodar novamente `condor_submit_dag condor/kfold_single_dnns.dag` para retomar apenas os nós que falharam e em seguida rodar `AGGREGATE`.
4. Ou rode manualmente a agregação estrita após confirmar os 5 folds:
   ```bash
   condor_submit condor/aggregate_kfold.sub
   ```

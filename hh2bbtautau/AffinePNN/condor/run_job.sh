#!/bin/bash
# ==============================================================================
# Wrapper de execucao para Worker Nodes do CERN HTCondor (lxplus / AlmaLinux 9)
# Uso: run_job.sh [--no-gpu] <diretorio_do_projeto> <script_python> [argumentos...]
# ==============================================================================
set -euo pipefail

REQUIRE_GPU="${REQUIRE_GPU:-1}"
if [ "${1:-}" = "--no-gpu" ]; then
    REQUIRE_GPU=0
    shift
fi

PROJECT_DIR="${1:?Informe o diretorio raiz do projeto como 1o argumento}"
SCRIPT_REL="${2:?Informe o script python (ex: scripts/train.py) como 2o argumento}"
shift 2

echo "=================================================================="
echo "[Condor Job] Host      : $(hostname -f 2>/dev/null || hostname)"
echo "[Condor Job] Data      : $(date -Iseconds)"
echo "[Condor Job] ClusterId : ${CONDOR_CLUSTER_ID:-local} | ProcId: ${CONDOR_PROC_ID:-0}"
echo "[Condor Job] RequireGPU: ${REQUIRE_GPU}"
echo "[Condor Job] Projeto   : ${PROJECT_DIR}"
echo "[Condor Job] Script    : ${SCRIPT_REL} $*"
echo "=================================================================="

# 1. Verificacao de ticket Kerberos (para leitura/escrita no EOS)
if command -v klist >/dev/null 2>&1; then
    if klist -s >/dev/null 2>&1; then
        echo "[Kerberos] Ticket valido:"
        klist | head -n 4 || true
    else
        echo "[AVISO] Nenhum ticket Kerberos valido detectado via klist -s (acesso ao EOS pode falhar)."
    fi
fi

# 2. Carregamento do ambiente LCG/CVMFS PRIMEIRO (antes de ativar .venv com --system-site-packages)
LCG_SETUP="${LCG_SETUP:-/cvmfs/sft.cern.ch/lcg/views/LCG_106_cuda/x86_64-el9-gcc11-opt/setup.sh}"
if [ -f "${LCG_SETUP}" ]; then
    echo "[Env] Carregando CVMFS LCG: ${LCG_SETUP}"
    set +u
    source "${LCG_SETUP}"
    set -u
else
    echo "[AVISO] LCG setup nao encontrado em ${LCG_SETUP}"
fi

# 3. Ativacao da virtualenv construida sobre o ambiente LCG
if [ -f "${PROJECT_DIR}/.venv/bin/activate" ]; then
    echo "[Env] Ativando virtualenv ${PROJECT_DIR}/.venv ..."
    set +u
    source "${PROJECT_DIR}/.venv/bin/activate"
    set -u
elif [ -n "${CONDA_PREFIX:-}" ] && [ -f "${CONDA_PREFIX}/bin/activate" ]; then
    echo "[Env] Ativando Conda ${CONDA_PREFIX} ..."
    set +u
    source "${CONDA_PREFIX}/bin/activate"
    set -u
else
    echo "[Env] Usando Python do ambiente LCG/sistema: $(which python3)"
fi

# 4. Variaveis recomendadas para TensorFlow / CUDA / Python
export PYTHONUNBUFFERED=1
export TF_CPP_MIN_LOG_LEVEL=1
export PYTHONPATH="${PROJECT_DIR}:${PYTHONPATH:-}"

# 5. Verificacao de versoes das dependencias principais
echo "[Deps] Python: $(python3 --version)"
python3 - <<'PY'
import importlib
for pkg in ("tensorflow", "numpy", "pandas", "sklearn", "pyarrow", "onnx", "onnxruntime", "tf2onnx", "mplhep"):
    try:
        mod = importlib.import_module(pkg)
        print(f"  - {pkg:12s}: {getattr(mod, '__version__', 'installed')}")
    except Exception as exc:
        print(f"  - {pkg:12s}: [MISSING/ERR] {exc}")
PY

# 6. Verificacao de acesso aos diretorios EOS passados via argumentos
PREV=""
for ARG in "$@"; do
    if [ "${PREV}" = "--parquet-dir" ]; then
        if [ ! -d "${ARG}" ]; then
            echo "[ERRO] Diretorio de Parquets inacessivel no worker: ${ARG}" >&2
            exit 2
        fi
        echo "[EOS] Parquet dir acessivel: ${ARG}"
    elif [ "${PREV}" = "--output-dir" ]; then
        mkdir -p "${ARG}" || {
            echo "[ERRO] Nao foi possivel criar/acessar output-dir: ${ARG}" >&2
            exit 3
        }
        echo "[EOS] Output dir gravavel: ${ARG}"
    fi
    PREV="${ARG}"
done

# 7. Verificacao obrigatoria de GPU (impede fallback silencioso para CPU)
if [ "${REQUIRE_GPU}" = "1" ]; then
    if ! command -v nvidia-smi >/dev/null 2>&1; then
        echo "[ERRO] nvidia-smi nao encontrado, mas REQUIRE_GPU=1. Abortando." >&2
        exit 4
    fi
    echo "[GPU] Placas visiveis via nvidia-smi:"
    nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
    python3 - <<'PY'
import sys
import tensorflow as tf
gpus = tf.config.list_physical_devices("GPU")
if not gpus:
    print("[ERRO] TensorFlow nao detectou nenhuma GPU! Abortando para evitar treino em CPU.", file=sys.stderr)
    sys.exit(5)
print("[GPU] TensorFlow detectou:", gpus)
PY
else
    echo "[CPU] Job configurado sem GPU (REQUIRE_GPU=0)."
fi

# 8. Execucao do script Python
cd "${PROJECT_DIR}"
python3 "${SCRIPT_REL}" "$@"
EXIT_CODE=$?

echo "=================================================================="
echo "[Condor Job] Finalizado em: $(date -Iseconds) | exit_code=${EXIT_CODE}"
echo "=================================================================="
exit "${EXIT_CODE}"

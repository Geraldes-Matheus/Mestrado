#!/usr/bin/env python3
"""Preflight Check completo para Worker Nodes do CERN HTCondor (AffinePNN).

Verifica ambiente Python/LCG/venv, TensorFlow/CUDA/cuDNN, GPU e VRAM minima (>= 15 GB),
operacao real na GPU, dependencias (NumPy, Pandas, sklearn, PyArrow, ONNX, ORT, tf2onnx, mplhep),
credenciais Kerberos, leitura de Parquets reais no EOS e escrita/remocao no diretorio de outputs.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import apply_overrides, load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preflight Check — CERN HTCondor / AffinePNN")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--parquet-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--min-vram-gb", type=float, default=15.0)
    parser.add_argument("--no-gpu", action="store_true", help="Permite rodar sem GPU (apenas testes locais)")
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    return parser.parse_args()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config, overrides=args.overrides)
    extra_ov = []
    if args.parquet_dir:
        extra_ov.append(f"paths.parquet_dir={args.parquet_dir}")
    if args.output_dir:
        extra_ov.append(f"paths.output_dir={args.output_dir}")
    if extra_ov:
        cfg = apply_overrides(cfg, extra_ov)

    pdir = Path(cfg["paths"]["parquet_dir"])
    odir = Path(cfg["paths"]["output_dir"])
    if not odir.is_absolute():
        odir = (PROJECT_ROOT / odir).resolve()

    checks: dict[str, dict[str, Any]] = {}
    failures: list[str] = []

    def record(name: str, ok: bool, detail: Any, mandatory: bool = True) -> None:
        checks[name] = {"ok": bool(ok), "mandatory": bool(mandatory), "detail": detail}
        status = "OK" if ok else ("FAIL" if mandatory else "WARN")
        print(f"[{status:4s}] {name}: {detail}")
        if not ok and mandatory:
            failures.append(f"{name}: {detail}")

    # 1-3. Python, LCG/CVMFS, Virtualenv
    record(
        "python",
        sys.version_info >= (3, 10),
        {"version": platform.python_version(), "executable": sys.executable},
    )
    lcg_env = {
        "LCG_RELEASE": os.environ.get("LCG_RELEASE"),
        "CVMFS_LCG_EXISTS": Path("/cvmfs/sft.cern.ch/lcg").exists(),
    }
    record("lcg_cvmfs", True, lcg_env, mandatory=False)
    record(
        "virtualenv",
        True,
        {"VIRTUAL_ENV": os.environ.get("VIRTUAL_ENV"), "sys_prefix": sys.prefix},
        mandatory=False,
    )

    # 4-8. Dependencias principais
    req_pkgs = [
        ("tensorflow", True),
        ("numpy", True),
        ("pandas", True),
        ("sklearn", True),
        ("pyarrow", True),
        ("onnx", True),
        ("onnxruntime", True),
        ("tf2onnx", True),
        ("mplhep", False),
    ]
    mods: dict[str, Any] = {}
    for pkg, mand in req_pkgs:
        try:
            m = importlib.import_module(pkg)
            mods[pkg] = m
            record(f"pkg_{pkg}", True, getattr(m, "__version__", "installed"), mandatory=mand)
        except Exception as exc:
            record(f"pkg_{pkg}", False, str(exc), mandatory=mand)

    # 5-7. TensorFlow CUDA/cuDNN, GPU e VRAM + operacao real na GPU
    if "tensorflow" in mods:
        tf = mods["tensorflow"]
        try:
            binfo = tf.sysconfig.get_build_info()
            cuda_info = {
                "cuda_version": binfo.get("cuda_version"),
                "cudnn_version": binfo.get("cudnn_version"),
                "is_cuda_build": tf.test.is_built_with_cuda(),
            }
            record("tf_cuda_build", True, cuda_info, mandatory=not args.no_gpu)
        except Exception as exc:
            record("tf_cuda_build", False, str(exc), mandatory=False)

        gpus = tf.config.list_physical_devices("GPU")
        if args.no_gpu:
            record("tf_gpu_devices", True, f"skip (--no-gpu), detected={len(gpus)}", mandatory=False)
        else:
            record("tf_gpu_devices", len(gpus) > 0, [g.name for g in gpus], mandatory=True)
            if gpus:
                try:
                    for g in gpus:
                        tf.config.experimental.set_memory_growth(g, True)
                    with tf.device("/GPU:0"):
                        a = tf.random.normal((512, 512))
                        b = tf.matmul(a, a)
                        val = float(tf.reduce_sum(b).numpy())
                    record("tf_gpu_matmul", True, f"GPU matmul OK (checksum={val:.3f})", mandatory=True)
                except Exception as exc:
                    record("tf_gpu_matmul", False, str(exc), mandatory=True)

            # VRAM via nvidia-smi
            if shutil.which("nvidia-smi"):
                try:
                    out = subprocess.check_output(
                        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
                        text=True,
                    ).strip()
                    first = out.splitlines()[0].split(",")
                    gpu_name = first[0].strip()
                    vram_mb = float(first[1].strip())
                    min_mb = float(args.min_vram_gb) * 1024.0 * 0.95
                    record(
                        "gpu_vram",
                        vram_mb >= min_mb,
                        {"name": gpu_name, "vram_mb": vram_mb, "required_min_mb": min_mb},
                        mandatory=True,
                    )
                except Exception as exc:
                    record("gpu_vram", False, str(exc), mandatory=True)
            else:
                record("gpu_vram", False, "nvidia-smi nao encontrado", mandatory=True)

    # 9. Kerberos
    if shutil.which("klist"):
        kres = subprocess.run(["klist", "-s"], capture_output=True, text=True)
        record("kerberos_ticket", kres.returncode == 0, "valid" if kres.returncode == 0 else "missing/expired", mandatory=False)
    else:
        record("kerberos_ticket", True, "klist nao disponivel neste host", mandatory=False)

    # 10. EOS Parquets: presenca de todos os esperados + leitura de 100 linhas reais
    eras = [str(e) for e in cfg["data"]["eras"]]
    groups = [str(g) for g in cfg["data"]["groups"]]
    expected = [pdir / f"{e}_{g}.parquet" for e in eras for g in groups]
    missing = [p.name for p in expected if not p.exists()]
    record(
        "parquet_files_present",
        pdir.exists() and len(missing) == 0,
        {"dir": str(pdir), "expected": len(expected), "missing": missing},
        mandatory=True,
    )
    if pdir.exists() and len(missing) == 0 and "pyarrow" in mods:
        import pyarrow.parquet as pq

        try:
            sample_pq = expected[0]
            pf = pq.ParquetFile(sample_pq)
            cols = cfg["features"]["columns_to_load"][:5]
            batch = next(pf.iter_batches(batch_size=100, columns=cols))
            record(
                "parquet_real_read",
                batch.num_rows > 0,
                {"file": sample_pq.name, "rows_read": int(batch.num_rows), "total_rows": int(pf.metadata.num_rows)},
                mandatory=True,
            )
        except Exception as exc:
            record("parquet_real_read", False, str(exc), mandatory=True)

    # 11. Escrita e remocao no diretorio de outputs
    try:
        odir.mkdir(parents=True, exist_ok=True)
        probe = odir / f".preflight_write_test_{os.getpid()}.tmp"
        probe.write_text("ok\n", encoding="utf-8")
        content = probe.read_text(encoding="utf-8").strip()
        probe.unlink()
        record("output_dir_writable", content == "ok" and not probe.exists(), str(odir), mandatory=True)
    except Exception as exc:
        record("output_dir_writable", False, str(exc), mandatory=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    report = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "hostname": socket.gethostname(),
        "condor_cluster_id": os.environ.get("CONDOR_CLUSTER_ID", "local"),
        "condor_proc_id": os.environ.get("CONDOR_PROC_ID", "0"),
        "status": "PASSED" if not failures else "FAILED",
        "failures": failures,
        "checks": checks,
    }
    try:
        report_path = odir / f"preflight_report_{ts}.json"
        _atomic_write_json(report_path, report)
        print(f"[INFO] Relatorio salvo em: {report_path}")
    except Exception as exc:
        print(f"[ERRO] Falha ao salvar relatorio de preflight: {exc}", file=sys.stderr)
        return 1

    if failures:
        print(f"\n[PREFLIGHT FALHOU] {len(failures)} requisito(s) obrigatorio(s) falharam.", file=sys.stderr)
        return 1
    print("\n[PREFLIGHT OK] Todos os requisitos obrigatorios passaram.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

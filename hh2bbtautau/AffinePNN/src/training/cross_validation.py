"""Orquestração de Validação Cruzada K-Fold rotativa (esquema CMS 3/1/1: 60% treino / 20% val / 20% teste OOF)."""

from __future__ import annotations

from datetime import datetime
import gc
import json
import os
import re
import socket
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras

from src.data.preprocessing import (
    assign_stratified_kfold_ids,
    build_fold_prepared_data,
    check_four_vectors,
    load_and_clean_all_from_config,
    make_inputs,
)
from src.data.sampler import pool_report
from src.data.weights import oversampling_frequency_weights
from src.evaluation.evaluate import evaluate_precomputed_scores, run_full_evaluation
from src.training.train import create_generator_for_model, kappa_tag, save_model_bundle, train_model
from src.utils.paths import OutputPaths


def _atomic_write_json(path: str | Path, payload: dict[str, Any]) -> None:
    """Escreve JSON de forma atômica (arquivo temporário + `os.replace`) para evitar corrida entre jobs."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, p)


def _atomic_write_csv(path: str | Path, df: pd.DataFrame) -> None:
    """Escreve CSV de forma atômica (arquivo temporário + `os.replace`)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.tmp.{os.getpid()}")
    df.to_csv(tmp, index=False)
    os.replace(tmp, p)


def save_oof_scores_npz(
    path: str | Path,
    scores_by_kappa: dict[float, dict[str, np.ndarray]],
    weight_scale: float = 1.0,
) -> None:
    """Salva predições OOF em `.npz` comprimido com dtypes compactos (`w` em float64)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    kappas = sorted(float(k) for k in scores_by_kappa.keys())
    payload: dict[str, np.ndarray] = {"kappas": np.asarray(kappas, dtype=np.float64)}
    for k in kappas:
        tag = kappa_tag(k)
        d = scores_by_kappa[k]
        for field in ("y", "cls", "pred_cls", "fold"):
            if field in d:
                payload[f"k{tag}__{field}"] = np.asarray(d[field], dtype=np.int8)
        if "idx" in d:
            idx_arr = np.asarray(d["idx"])
            idx_dtype = np.int32 if (len(idx_arr) == 0 or int(np.max(idx_arr)) < 2**31) else np.int64
            payload[f"k{tag}__idx"] = idx_arr.astype(idx_dtype)
        for field in ("s", "probs"):
            if field in d:
                payload[f"k{tag}__{field}"] = np.asarray(d[field], dtype=np.float32)
        if "w" in d:
            payload[f"k{tag}__w"] = np.asarray(d["w"], dtype=np.float64) * float(weight_scale)

    tmp = p.with_name(f"{p.name}.tmp.{os.getpid()}.npz")
    np.savez_compressed(tmp, **payload)
    os.replace(tmp, p)


def load_oof_scores_npz(path: str | Path) -> dict[float, dict[str, np.ndarray]]:
    """Carrega predições OOF salvas por `save_oof_scores_npz`."""
    out: dict[float, dict[str, np.ndarray]] = {}
    with np.load(path, allow_pickle=False) as npz:
        kappas = [float(k) for k in npz["kappas"]]
        for k in kappas:
            tag = kappa_tag(k)
            prefix = f"k{tag}__"
            entry: dict[str, np.ndarray] = {}
            for key in npz.files:
                if key.startswith(prefix):
                    entry[key[len(prefix) :]] = npz[key]
            out[k] = entry
    return out


def _concat_oof_scores(
    fold_score_files: list[Path],
    lumi_scale: float = 1.0,
) -> dict[float, dict[str, np.ndarray]]:
    """Concatena dicionários `scores_by_kappa` de múltiplos folds e ajusta luminosidade se parcial."""
    by_kappa: dict[float, dict[str, list[np.ndarray]]] = {}
    for fp in fold_score_files:
        sc = load_oof_scores_npz(fp)
        for k, d in sc.items():
            kf = float(k)
            bucket = by_kappa.setdefault(kf, {})
            for field, arr in d.items():
                bucket.setdefault(field, []).append(arr)

    merged: dict[float, dict[str, np.ndarray]] = {}
    for k, fields in by_kappa.items():
        merged[k] = {field: np.concatenate(parts, axis=0) for field, parts in fields.items()}
        if float(lumi_scale) != 1.0 and "w" in merged[k]:
            merged[k]["w"] = merged[k]["w"] * float(lumi_scale)
    return merged


def _merge_binary_metrics_csv(metrics_dir: Path, df_new: pd.DataFrame, model_col: str = "modelo") -> None:
    """Atualiza `binary_metrics_test.csv` preservando modelos de execuções anteriores no mesmo fold."""
    combined_path = metrics_dir / "binary_metrics_test.csv"
    if combined_path.exists():
        df_old = pd.read_csv(combined_path)
        col = model_col if model_col in df_old.columns else ("model" if "model" in df_old.columns else None)
        if col is not None and model_col in df_new.columns:
            new_models = set(df_new[model_col].astype(str).unique())
            df_old = df_old[~df_old[col].astype(str).isin(new_models)]
            df_merged = pd.concat([df_old, df_new], ignore_index=True) if not df_old.empty else df_new
        else:
            df_merged = df_new
    else:
        df_merged = df_new
    _atomic_write_csv(combined_path, df_merged)


def _resolve_expected_models_and_kappas(
    cfg: dict[str, Any],
    expected_model_keys: list[str] | None,
) -> tuple[list[str], list[str], list[float]]:
    """Resolve nomes esperados de checkpoints, modelos avaliados/OOF e valores de κ_λ."""
    from src.training.train import expand_single_kappa_models

    cfg_exp, resolved_keys = expand_single_kappa_models(cfg, model_keys=expected_model_keys)
    single_prefix = cfg_exp.get("training", {}).get("single_kappa_name_prefix", "SingleDNN")
    single_ind_re = re.compile(rf"^{re.escape(single_prefix)}_kl")

    expected_ckpt_models: list[str] = []
    expected_eval_models: list[str] = []
    for m_key in resolved_keys:
        m_name = str(cfg_exp["models"][m_key].get("name", m_key))
        if m_name not in expected_ckpt_models:
            expected_ckpt_models.append(m_name)
        eval_name = single_prefix if single_ind_re.match(m_name) else m_name
        if eval_name not in expected_eval_models:
            expected_eval_models.append(eval_name)

    phys = cfg_exp.get("physics", {})
    if "kappa_grid" in phys and phys["kappa_grid"]:
        expected_kappas = sorted(float(k) for k in phys["kappa_grid"])
    elif "kappa_map" in phys and phys["kappa_map"]:
        expected_kappas = sorted(float(k) for k in phys["kappa_map"].values())
    else:
        expected_kappas = [0.0, 1.0, 2.45, 5.0]

    return expected_ckpt_models, expected_eval_models, expected_kappas


def _validate_kfold_artifacts_strict(
    cv_dir: Path,
    cfg: dict[str, Any],
    expected_n_folds: int,
    ref_meta: dict[str, Any] | None,
    expected_model_keys: list[str] | None = None,
) -> None:
    """Valida rigorosamente todos os artefatos dos folds antes de gravar qualquer saída agregada."""
    if expected_n_folds <= 0:
        raise RuntimeError("Nenhum fold esperado encontrado para agregação.")

    expected_ckpt_models, expected_eval_models, expected_kappas = _resolve_expected_models_and_kappas(
        cfg=cfg,
        expected_model_keys=expected_model_keys,
    )
    single_prefix = cfg.get("training", {}).get("single_kappa_name_prefix", "SingleDNN")
    single_ind_re = re.compile(rf"^{re.escape(single_prefix)}_kl")
    required_oof_fields = ("y", "s", "w", "cls", "pred_cls", "fold", "idx")

    baseline_meta_sig: tuple[Any, Any, Any] | None = (
        (ref_meta.get("n_folds"), ref_meta.get("seed"), ref_meta.get("n_events"))
        if ref_meta is not None
        else None
    )

    for f_idx in range(expected_n_folds):
        fdir = cv_dir / f"fold_{f_idx}"
        if not fdir.is_dir():
            raise RuntimeError(f"Agregação bloqueada: diretório ausente {fdir}")

        cv_meta_f = fdir / "cv_meta.json"
        if not cv_meta_f.exists():
            raise RuntimeError(f"Fold {f_idx} incompleto: ausente {cv_meta_f}")
        with open(cv_meta_f, "r", encoding="utf-8") as f:
            mf = json.load(f)
        if int(mf.get("fold_idx", -1)) != f_idx:
            raise RuntimeError(f"Fold {f_idx} inconsistente: cv_meta.json tem fold_idx={mf.get('fold_idx')}.")
        if int(mf.get("n_folds", -1)) != expected_n_folds:
            raise RuntimeError(
                f"Fold {f_idx} inconsistente: cv_meta.json tem n_folds={mf.get('n_folds')} != {expected_n_folds}."
            )
        sig = (mf.get("n_folds"), mf.get("seed"), mf.get("n_events"))
        if baseline_meta_sig is None:
            baseline_meta_sig = sig
        elif sig != baseline_meta_sig:
            raise RuntimeError(
                f"Fold {f_idx} incompatível com os demais/meta de referência: {sig} != {baseline_meta_sig}."
            )

        ckpt_dir = fdir / "checkpoints"
        if not (ckpt_dir / "normalization_train_only.csv").exists():
            raise RuntimeError(f"Fold {f_idx} incompleto: ausente {ckpt_dir / 'normalization_train_only.csv'}")
        if not (ckpt_dir / "config_encoders.json").exists():
            raise RuntimeError(f"Fold {f_idx} incompleto: ausente {ckpt_dir / 'config_encoders.json'}")

        for m_name in expected_ckpt_models:
            for req_file in (
                ckpt_dir / f"model_{m_name}.keras",
                ckpt_dir / f"history_{m_name}.json",
                ckpt_dir / f"meta_{m_name}.json",
            ):
                if not req_file.exists():
                    raise RuntimeError(f"Fold {f_idx} incompleto: ausente {req_file}")

        mdir = fdir / "metrics"
        per_model_csvs = sorted(mdir.glob("binary_metrics_test_*.csv")) if mdir.exists() else []
        if per_model_csvs:
            df_f = pd.concat([pd.read_csv(p) for p in per_model_csvs], ignore_index=True)
        elif (mdir / "binary_metrics_test.csv").exists():
            df_f = pd.read_csv(mdir / "binary_metrics_test.csv")
        else:
            raise RuntimeError(f"Fold {f_idx} incompleto: ausente métricas de teste em {mdir}")

        if df_f.empty:
            raise RuntimeError(f"Fold {f_idx} incompleto: tabela de métricas vazia em {mdir}")
        mcol = "modelo" if "modelo" in df_f.columns else ("model" if "model" in df_f.columns else None)
        if mcol is None or "kappa" not in df_f.columns:
            raise RuntimeError(f"Fold {f_idx} inválido: colunas esperadas de modelo/kappa ausentes em {mdir}")
        if (df_f[mcol].astype(str) == single_prefix).any():
            df_f = df_f[~df_f[mcol].astype(str).str.match(single_ind_re)]
        present_metric_models = set(df_f[mcol].astype(str).unique())
        missing_metric_models = [m for m in expected_eval_models if m not in present_metric_models]
        if missing_metric_models:
            raise RuntimeError(
                f"Fold {f_idx} incompleto: modelos ausentes nas métricas {missing_metric_models} "
                f"(presentes: {sorted(present_metric_models)})."
            )
        for m_name in expected_eval_models:
            sub_k = df_f.loc[df_f[mcol].astype(str) == m_name, "kappa"].to_numpy(dtype=np.float64)
            missing_k = [k for k in expected_kappas if not np.any(np.isclose(sub_k, k, atol=1e-6))]
            if missing_k:
                raise RuntimeError(
                    f"Fold {f_idx} incompleto: κ_λ ausentes em métricas de '{m_name}': {missing_k}."
                )

        pred_dir = fdir / "predictions"
        ref_idx_by_kappa: dict[float, np.ndarray] = {}
        for m_name in expected_eval_models:
            npz_path = pred_dir / f"oof_scores_{m_name}.npz"
            if not npz_path.exists():
                raise RuntimeError(f"Fold {f_idx} incompleto: arquivo OOF ausente {npz_path}")
            with np.load(npz_path, allow_pickle=False) as npz:
                if "kappas" not in npz.files:
                    raise RuntimeError(f"Arquivo OOF inválido (sem 'kappas'): {npz_path}")
                file_kappas = [float(k) for k in npz["kappas"]]
                for k in expected_kappas:
                    matched = [fk for fk in file_kappas if np.isclose(fk, k, atol=1e-6)]
                    if not matched:
                        raise RuntimeError(
                            f"Fold {f_idx} incompleto: κ_λ={k} ausente em {npz_path} (presentes: {file_kappas})."
                        )
                    tag = kappa_tag(matched[0])
                    for field in required_oof_fields:
                        key = f"k{tag}__{field}"
                        if key not in npz.files:
                            raise RuntimeError(f"Arquivo OOF incompleto ({npz_path}): campo ausente '{key}'.")
                    idx_arr = npz[f"k{tag}__idx"]
                    fold_arr = npz[f"k{tag}__fold"]
                    if len(idx_arr) == 0 or len(idx_arr) != len(fold_arr):
                        raise RuntimeError(f"Arquivo OOF inválido ({npz_path}, κ={k}): tamanhos incompatíveis.")
                    if not np.all(fold_arr == f_idx):
                        raise RuntimeError(
                            f"Arquivo OOF inconsistente ({npz_path}, κ={k}): campo 'fold' difere de {f_idx}."
                        )
                    if len(np.unique(idx_arr)) != len(idx_arr):
                        raise RuntimeError(
                            f"Arquivo OOF inválido ({npz_path}, κ={k}): índices 'idx' duplicados no fold {f_idx}."
                        )
                    if k not in ref_idx_by_kappa:
                        ref_idx_by_kappa[k] = np.array(idx_arr, copy=True)
                    elif not np.array_equal(ref_idx_by_kappa[k], idx_arr):
                        raise RuntimeError(
                            f"Fold {f_idx} inconsistente (κ={k}): 'idx' de '{m_name}' difere dos demais modelos OOF."
                        )


def aggregate_kfold_results(
    cv_root: str | Path,
    cfg: dict[str, Any],
    n_folds: int | None = None,
    verbose: bool = True,
    require_all_folds: bool = False,
    expected_model_keys: list[str] | None = None,
) -> dict[str, Any]:
    """Agrega métricas por fold (média ± std) e executa avaliação OOF combinada em `cv_root/cv_summary/`."""
    cv_dir = Path(cv_root)

    meta_path = cv_dir / "fold_assignments_meta.json"
    ref_meta: dict[str, Any] | None = None
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            ref_meta = json.load(f)

    if n_folds is None:
        fold_dirs = sorted(
            [p for p in cv_dir.glob("fold_*") if p.is_dir() and p.name.split("_")[-1].isdigit()],
            key=lambda p: int(p.name.split("_")[-1]),
        )
    else:
        fold_dirs = [cv_dir / f"fold_{k}" for k in range(int(n_folds)) if (cv_dir / f"fold_{k}").is_dir()]

    expected_n_folds = (
        int(n_folds)
        if n_folds is not None
        else (int(ref_meta["n_folds"]) if ref_meta and "n_folds" in ref_meta else len(fold_dirs))
    )

    if require_all_folds:
        _validate_kfold_artifacts_strict(
            cv_dir=cv_dir,
            cfg=cfg,
            expected_n_folds=expected_n_folds,
            ref_meta=ref_meta,
            expected_model_keys=expected_model_keys,
        )

    summary_dir = cv_dir / "cv_summary"
    summary_dir.mkdir(parents=True, exist_ok=True)

    single_prefix = cfg.get("training", {}).get("single_kappa_name_prefix", "SingleDNN")
    single_ind_re = re.compile(rf"^{re.escape(single_prefix)}_kl")

    completed_folds: list[int] = []
    fold_frames: list[pd.DataFrame] = []
    oof_files_by_model: dict[str, list[tuple[int, Path]]] = {}

    for fdir in fold_dirs:
        fold_idx = int(fdir.name.split("_")[-1])
        cv_meta_f = fdir / "cv_meta.json"
        if cv_meta_f.exists() and ref_meta is not None:
            with open(cv_meta_f, "r", encoding="utf-8") as f:
                mf = json.load(f)
            if (mf.get("n_folds"), mf.get("seed"), mf.get("n_events")) != (
                ref_meta.get("n_folds"),
                ref_meta.get("seed"),
                ref_meta.get("n_events"),
            ):
                print(f"[AVISO] {fdir.name} ignorado: gerado com outra configuração de CV ({mf}).")
                continue

        mdir = fdir / "metrics"
        per_model_csvs = sorted(mdir.glob("binary_metrics_test_*.csv")) if mdir.exists() else []
        df_f: pd.DataFrame | None = None
        if per_model_csvs:
            df_f = pd.concat([pd.read_csv(p) for p in per_model_csvs], ignore_index=True)
        elif (mdir / "binary_metrics_test.csv").exists():
            df_f = pd.read_csv(mdir / "binary_metrics_test.csv")

        if df_f is not None and not df_f.empty:
            mcol = "modelo" if "modelo" in df_f.columns else ("model" if "model" in df_f.columns else None)
            if mcol is not None and (df_f[mcol].astype(str) == single_prefix).any():
                df_f = df_f[~df_f[mcol].astype(str).str.match(single_ind_re)].copy()
            df_f.insert(0, "fold", fold_idx)
            fold_frames.append(df_f)
            completed_folds.append(fold_idx)

        pred_dir = fdir / "predictions"
        if pred_dir.exists():
            for npz_path in sorted(pred_dir.glob("oof_scores_*.npz")):
                m_name = npz_path.stem[len("oof_scores_") :]
                oof_files_by_model.setdefault(m_name, []).append((fold_idx, npz_path))

    if single_prefix in oof_files_by_model:
        oof_files_by_model = {
            m: files for m, files in oof_files_by_model.items() if not single_ind_re.match(m)
        }

    folds_df = pd.concat(fold_frames, ignore_index=True) if fold_frames else pd.DataFrame()
    summary_df = pd.DataFrame()
    if not folds_df.empty:
        _atomic_write_csv(summary_dir / "cv_folds_metrics.csv", folds_df)
        model_col = "modelo" if "modelo" in folds_df.columns else "model"
        num_cols = [
            c
            for c in folds_df.select_dtypes(include=[np.number]).columns
            if c not in ("fold", "kappa")
        ]
        if num_cols:
            agg = folds_df.groupby([model_col, "kappa"], as_index=False)[num_cols].agg(["mean", "std"])
            agg.columns = [
                f"{col[0]}_{col[1]}" if col[1] else col[0]
                for col in agg.columns.to_flat_index()
            ]
            summary_df = agg
            _atomic_write_csv(summary_dir / "cv_mean_std_metrics.csv", summary_df)
            if verbose:
                cols_show = [
                    c
                    for c in (
                        model_col,
                        "kappa",
                        "auc_w_mean",
                        "auc_w_std",
                        "pr_auc_mean",
                        "pr_auc_std",
                        "sigma_ratio_mean",
                        "sigma_ratio_std",
                    )
                    if c in summary_df.columns
                ]
                if cols_show:
                    print("\nResumo K-Fold (média ± std entre folds):")
                    print(summary_df[cols_show].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    fold_sets = {m_name: tuple(idx for idx, _ in files) for m_name, files in oof_files_by_model.items()}
    if len(set(fold_sets.values())) > 1:
        msg = f"Modelos com conjuntos diferentes de folds concluídos no OOF: {fold_sets}"
        if require_all_folds:
            raise RuntimeError(msg)
        print(f"[AVISO] {msg}")

    if require_all_folds:
        expected_set = set(range(expected_n_folds))
        if expected_n_folds <= 0:
            raise RuntimeError("Nenhum fold esperado encontrado para agregação.")
        missing_folds = sorted(expected_set - set(completed_folds))
        if missing_folds:
            raise RuntimeError(
                f"Agregação bloqueada: folds ausentes/incompletos ({missing_folds}). "
                f"Concluídos: {sorted(completed_folds)} / esperados: {sorted(expected_set)}."
            )
        for f_idx in sorted(expected_set):
            ckpt_dir = cv_dir / f"fold_{f_idx}" / "checkpoints"
            if not (ckpt_dir / "normalization_train_only.csv").exists():
                raise RuntimeError(f"Fold {f_idx} incompleto: ausente {ckpt_dir / 'normalization_train_only.csv'}")
            if not (ckpt_dir / "config_encoders.json").exists():
                raise RuntimeError(f"Fold {f_idx} incompleto: ausente {ckpt_dir / 'config_encoders.json'}")
            if not list(ckpt_dir.glob("model_*.keras")):
                raise RuntimeError(f"Fold {f_idx} incompleto: nenhum checkpoint model_*.keras em {ckpt_dir}")
        for m_name, idx_set in fold_sets.items():
            m_missing = sorted(expected_set - set(idx_set))
            if m_missing:
                raise RuntimeError(
                    f"Agregação bloqueada: modelo '{m_name}' sem predições OOF para os folds {m_missing}."
                )

    oof_scores: dict[str, dict[float, dict[str, np.ndarray]]] = {}
    for m_name, idx_and_files in oof_files_by_model.items():
        if not idx_and_files:
            continue
        files = [fp for _, fp in sorted(idx_and_files, key=lambda x: x[0])]
        n_done = len(files)
        lumi_scale = 1.0
        if expected_n_folds > 0 and n_done < expected_n_folds:
            lumi_scale = float(expected_n_folds) / float(n_done)
            print(
                f"[AVISO] {m_name}: OOF parcial com {n_done}/{expected_n_folds} folds; "
                f"pesos reescalados por {lumi_scale:.3f}."
            )
        oof_scores[m_name] = _concat_oof_scores(files, lumi_scale=lumi_scale)

    oof_eval: dict[str, Any] | None = None
    if oof_scores:
        oof_eval = evaluate_precomputed_scores(
            scores=oof_scores,
            cfg=cfg,
            split_label="oof",
            metrics_dir=summary_dir,
            verbose=verbose,
        )

    _atomic_write_json(
        summary_dir / "aggregation_manifest.json",
        {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "expected_n_folds": expected_n_folds,
            "completed_folds": sorted(completed_folds),
            "models": sorted(oof_scores.keys()),
            "require_all_folds": bool(require_all_folds),
            "ref_meta": ref_meta,
        },
    )

    return {
        "folds_df": folds_df,
        "summary_df": summary_df,
        "oof_eval": oof_eval,
        "completed_folds": completed_folds,
        "summary_dir": summary_dir,
    }


def load_kfold_oof_results(
    cv_root: str | Path,
    cfg: dict[str, Any],
    verbose: bool = True,
) -> dict[str, Any]:
    """Carrega e agrega resultados de validação cruzada já salvos em `cv_root` (para notebooks/análise)."""
    return aggregate_kfold_results(cv_root=cv_root, cfg=cfg, verbose=verbose)


def run_kfold_training(
    cfg: dict[str, Any],
    model_keys: list[str],
    out_paths: OutputPaths,
    folds_to_run: list[int] | None = None,
    skip_eval: bool = False,
    should_export: bool = True,
    run_aggregate: bool = True,
    require_all_folds: bool = False,
    logger: Any = None,
) -> dict[str, Any]:
    """Executa treinamento com Validação Cruzada K-Fold rotativa 3/1/1 (60% treino / 20% val / 20% teste OOF)."""
    cv_cfg = cfg.get("cross_validation", {})
    n_folds = int(cv_cfg.get("n_folds", 5))
    folds = list(range(n_folds)) if folds_to_run is None else [int(f) for f in folds_to_run]

    def _log(msg: str, *args: Any) -> None:
        if logger is not None:
            logger.info(msg, *args)
        else:
            print(msg % args if args else msg)

    df_all, file_info, quality_report = load_and_clean_all_from_config(cfg, verbose=True)
    fold_ids = assign_stratified_kfold_ids(df_all, n_folds=n_folds, seed=cfg["seed"], verbose=True)
    n_events_total = int(len(df_all))

    # Diagnóstico de distribuição dos pools de amostragem (sample, era) entre os folds
    if "sample" in df_all.columns and "era" in df_all.columns:
        pool_counts = pd.crosstab(
            [
                df_all["sample"].astype(str),
                df_all["era"].astype(str),
            ],
            pd.Series(fold_ids, name="fold"),
        )
        pool_fractions = pool_counts.div(pool_counts.sum(axis=1), axis=0)
        max_deviation = (pool_fractions - 1.0 / n_folds).abs().max(axis=1)
        print("\nSampling-pool distribution across folds:")
        print("Minimum events per sample-era pool:", int(pool_counts.sum(axis=1).min()))
        print("Maximum deviation from expected fold fraction:", float(max_deviation.max()))
        print("\nPools with largest deviations:")
        print(max_deviation.sort_values(ascending=False).head(15).to_string())

    cv_root = out_paths.root / "cv"
    cv_root.mkdir(parents=True, exist_ok=True)
    meta_file = cv_root / "fold_assignments_meta.json"
    if not meta_file.exists() or folds_to_run is None:
        _atomic_write_json(
            meta_file,
            {
                "n_folds": n_folds,
                "scheme": cv_cfg.get("scheme", "cms_3_1_1"),
                "seed": int(cfg["seed"]),
                "n_events": n_events_total,
            },
        )

    single_prefix = cfg.get("training", {}).get("single_kappa_name_prefix", "SingleDNN")
    single_ind_re = re.compile(rf"^{re.escape(single_prefix)}_kl")

    checked_fv = False
    for fold_idx in folds:
        _log("=== K-Fold CV: iniciando fold %d/%d ===", fold_idx + 1, n_folds)
        fold_paths = OutputPaths.from_root(cv_root / f"fold_{fold_idx}", create=True)
        _atomic_write_json(
            fold_paths.root / "cv_meta.json",
            {
                "fold_idx": int(fold_idx),
                "n_folds": n_folds,
                "seed": int(cfg["seed"]),
                "n_events": n_events_total,
                "scheme": cv_cfg.get("scheme", "cms_3_1_1"),
                "hostname": socket.gethostname(),
                "condor_cluster_id": os.environ.get("CONDOR_CLUSTER_ID", "local"),
                "condor_proc_id": os.environ.get("CONDOR_PROC_ID", "0"),
            },
        )

        fold_data = build_fold_prepared_data(
            df_all=df_all,
            fold_ids=fold_ids,
            fold_idx=fold_idx,
            n_folds=n_folds,
            cfg=cfg,
            save_checkpoints_dir=fold_paths.checkpoints,
            file_info=file_info,
            quality_report=quality_report,
            verbose=True,
        )
        # Each Condor worker processes exactly one fold.
        # Release the original full DataFrame after the fold data is prepared.
        if len(folds) == 1:
            del df_all, fold_ids
            gc.collect()
        if not file_info.empty:
            _atomic_write_csv(fold_paths.metrics / "parquet_files_used.csv", file_info)

        if not checked_fv:
            check_four_vectors(
                x_cont=fold_data.x_cont["train"],
                x_cat=fold_data.x_cat["train"],
                scaler=fold_data.scaler,
                continuous_features=cfg["features"]["continuous_features"],
                lbn_particles=cfg["features"]["lbn_particles"],
                mask_bjet1_without_pair=bool(cfg["features"].get("mask_bjet1_always_on_no_pair", False)),
                strict=True,
                verbose=True,
            )
            checked_fv = True

        val_df = fold_data.splits["val"]
        val_y = val_df["label"].to_numpy()
        val_inputs = make_inputs(
            fold_data.x_cont["val"],
            fold_data.x_cat["val"],
            val_df["kappa_eval"].to_numpy(),
            kappa_norm=cfg["physics"]["kappa_norm"],
        )

        fold_models: dict[str, keras.Model] = {}
        fold_meta: dict[str, Any] = {}
        fold_hist: dict[str, dict[str, list[float]]] = {}
        saved_pool_report = False

        for m_key in model_keys:
            if m_key not in cfg["models"]:
                raise KeyError(f"Modelo '{m_key}' não definido em configs. Disponíveis: {list(cfg['models'])}")
            m_name = cfg["models"][m_key].get("name", m_key)

            gen = create_generator_for_model(cfg, m_key, fold_data, seed=int(cfg["seed"]) + fold_idx)
            if not saved_pool_report and cfg["models"][m_key].get("train_kappas") is None:
                pool_df = pool_report(gen, steps=len(gen), epochs=cfg["training"]["epochs"], verbose=False)
                pool_df.to_csv(fold_paths.metrics / "training_pool_report.csv", index=False)
                saved_pool_report = True

            val_w = oversampling_frequency_weights(
                val_df,
                gen,
                class_fraction=cfg["sampling"]["class_batch_fraction"],
                clip=cfg["sampling"]["val_freq_clip"],
            )

            model, hist_dict, meta = train_model(
                cfg=cfg,
                model_key=m_key,
                generator=gen,
                scaler=fold_data.scaler,
                cat_vocab_sizes=fold_data.cat_preprocessor.vocab_sizes,
                val_data=(val_inputs, val_y, val_w),
                seed=int(cfg["seed"]) + fold_idx,
                name=m_name,
            )
            save_model_bundle(fold_paths, m_name, model, hist_dict, meta)
            _log(
                "[Fold %d] Modelo %s salvo (melhor época=%d, val_loss=%.4f, tempo=%.1fs)",
                fold_idx,
                m_name,
                meta["best_epoch"],
                meta["best_val_loss"],
                meta["elapsed_seconds"],
            )
            fold_models[m_name] = model
            fold_meta[m_name] = meta
            fold_hist[m_name] = hist_dict
            del gen, val_w

        snap_path = fold_paths.checkpoints / "run_config_snapshot.json"
        merged_models_meta = dict(fold_meta)
        if snap_path.exists():
            with open(snap_path, "r", encoding="utf-8") as f:
                old_snap = json.load(f)
            merged_models_meta = {**old_snap.get("models_trained", {}), **fold_meta}
        _atomic_write_json(
            snap_path,
            {"config": cfg, "fold_idx": int(fold_idx), "models_trained": merged_models_meta},
        )

        if not skip_eval and fold_models:
            fold_eval = run_full_evaluation(
                models=fold_models,
                data=fold_data,
                cfg=cfg,
                split="test",
                metrics_dir=None,
                verbose=True,
                include_individual_single_kappas=False,
            )
            fold_eval_tables = list(fold_eval["tables"].values())
            if fold_eval_tables:
                df_fold_bin = pd.concat(fold_eval_tables, ignore_index=True)
                for m_name, t_df in fold_eval["tables"].items():
                    _atomic_write_csv(fold_paths.metrics / f"binary_metrics_test_{m_name}.csv", t_df)
                _merge_binary_metrics_csv(fold_paths.metrics, df_fold_bin, model_col="modelo")

            test_orig_idx = fold_data.splits["test"]["_orig_idx"].to_numpy(np.int64)
            has_composite_single = single_prefix in fold_eval["scores"]
            for m_name, sc_dict in fold_eval["scores"].items():
                if has_composite_single and single_ind_re.match(m_name):
                    continue
                oof_dict: dict[float, dict[str, np.ndarray]] = {}
                for k, d in sc_dict.items():
                    d_out = dict(d)
                    if "idx" in d_out:
                        d_out["idx"] = test_orig_idx[np.asarray(d_out["idx"], dtype=np.int64)]
                    n_rows = len(d_out["y"]) if "y" in d_out else len(d_out["s"])
                    d_out["fold"] = np.full(n_rows, int(fold_idx), dtype=np.int8)
                    oof_dict[k] = d_out
                save_oof_scores_npz(
                    fold_paths.predictions / f"oof_scores_{m_name}.npz",
                    oof_dict,
                    weight_scale=1.0 / float(n_folds),
                )

        if should_export and fold_models:
            from src.models.export import export_complete_model_bundle

            exp_cfg = cfg.get("export", {})
            export_dir = fold_paths.root / exp_cfg.get("dir", "exported_models")
            for m_name, model in fold_models.items():
                export_complete_model_bundle(
                    model_name=m_name,
                    model=model,
                    scaler=fold_data.scaler,
                    cat_preprocessor=fold_data.cat_preprocessor,
                    cfg=cfg,
                    export_root_dir=export_dir,
                    history_dict=fold_hist.get(m_name),
                    meta_dict=fold_meta.get(m_name),
                    opset=int(exp_cfg.get("onnx_opset", 17)),
                    verify_parity=True,
                )

        fold_models.clear()
        del fold_data, val_df, val_inputs
        keras.backend.clear_session()
        gc.collect()
        try:
            tf.config.experimental.enable_tensor_float_32_execution(False)
        except Exception:
            pass

    if "df_all" in locals():
        del df_all
    if "fold_ids" in locals():
        del fold_ids
    gc.collect()

    if not run_aggregate:
        return {"cv_root": cv_root, "folds_ran": folds, "aggregated": False}

    return aggregate_kfold_results(
        cv_root=cv_root,
        cfg=cfg,
        n_folds=n_folds,
        verbose=True,
        require_all_folds=require_all_folds,
    )

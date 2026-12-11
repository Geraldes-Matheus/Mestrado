"""Split estratificado, pré-processamento físico, padronização (treino-only), embeddings e checagem de 4-vetores."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.data.parquet_dataset import (
    clean_and_check_data_quality,
    load_all_parquets,
    short_cat_name,
)


def add_eval_kappa(df: pd.DataFrame, kappa_grid: np.ndarray, seed: int) -> None:
    """Atribui `kappa_eval`: sinal mantém seu κ_λ real; fundo sorteia 1x de `kappa_grid` (fixo para avaliação)."""
    rng = np.random.default_rng(seed)
    k = df["kappa_lambda"].to_numpy(np.float32).copy()
    is_bkg = df["label"].to_numpy() != 2
    k[is_bkg] = rng.choice(np.asarray(kappa_grid, dtype=np.float32), size=int(is_bkg.sum()))
    df["kappa_eval"] = k


def stratified_split(
    df_all: pd.DataFrame,
    split_fractions: dict[str, float],
    kappa_grid: list[float] | np.ndarray,
    seed: int = 42,
    class_labels: dict[int, str] | None = None,
    verbose: bool = True,
) -> dict[str, pd.DataFrame]:
    """Divide `df_all` em `train`, `val` e `test` estratificado por `(parquet_group, era)`.

    Reescala `w_phys` por `1 / frac` em cada split para preservar os rendimentos na luminosidade total.
    """
    f_tr = float(split_fractions["train"])
    f_va = float(split_fractions["val"])
    f_te = float(split_fractions["test"])
    if abs(f_tr + f_va + f_te - 1.0) >= 1e-6:
        raise ValueError(f"As frações de split devem somar 1.0, recebido: {split_fractions}")

    strat = df_all["parquet_group"].astype(str) + "_" + df_all["era"].astype(str)
    idx_all = np.arange(len(df_all))
    idx_tr, idx_tmp = train_test_split(idx_all, test_size=1.0 - f_tr, random_state=seed, stratify=strat)
    idx_va, idx_te = train_test_split(
        idx_tmp,
        test_size=f_te / (f_va + f_te),
        random_state=seed,
        stratify=strat.iloc[idx_tmp],
    )

    def _take(idx: np.ndarray, frac: float) -> pd.DataFrame:
        d = df_all.iloc[np.sort(idx)].reset_index(drop=True)
        d["w_phys"] = d["w_phys"] / frac
        return d

    splits = {
        "train": _take(idx_tr, f_tr),
        "val": _take(idx_va, f_va),
        "test": _take(idx_te, f_te),
    }

    kgrid_arr = np.asarray(kappa_grid, dtype=np.float32)
    for i, (split_name, d) in enumerate(splits.items()):
        add_eval_kappa(d, kgrid_arr, seed + 100 + i)
        if verbose:
            cls_str = ""
            if class_labels:
                cls_str = " | " + " ".join(
                    f"{class_labels[c]}={int((d['label'] == c).sum()):,d}" for c in class_labels
                )
            print(f"{split_name:5s}: {len(d):>9,d} eventos{cls_str}")

    return splits


BJET1_P4_COLS: tuple[str, ...] = (
    "reg_dnn_moe_bjet1_e",
    "reg_dnn_moe_bjet1_px",
    "reg_dnn_moe_bjet1_py",
    "reg_dnn_moe_bjet1_pz",
)


def apply_physical_preprocessing(
    df: pd.DataFrame,
    continuous_features: list[str],
    cov_cols: list[str],
    missing_masks: dict[str, str | list[str]],
    mask_bjet1_always_on_no_pair: bool = False,
) -> pd.DataFrame:
    """Pré-processamento físico idempotente (Seção 5 / AN-25-103 Seção 5.2.2):
    1. Objetos opcionais ausentes (`has_jet_pair==0` -> `bjet2/hbb/htthbb`, `has_fatjet==0` -> `fatjet/httfatjet`)
       viram NaN (para receberem z=0 após padronização, enquanto a LBN os zera via flags categóricas).
    2. Para `bjet1`:
       - Evento 1-jet (`has_jet_pair==0` e `bjet1_e > 0`, com `mask_bjet1_always_on_no_pair=False`): preserva `bjet1`.
       - Evento 0-jet (`has_jet_pair==0` e `bjet1_e <= 0` ou NaN) ou `mask_bjet1_always_on_no_pair=True`:
         MANTÉM os 4 componentes físicos `bjet1_(e,px,py,pz) = 0.0` ANTES da padronização z-score
         (para que `FourVectorsFromFeatures` reconstrua `(0,0,0,0)` físico em vez da média `μ`!),
         e converte apenas os scores auxiliares de tagging (`bjet1_tag_*`, `bjet1_hhbtag`) em NaN.
    3. Covariâncias da MET recebem compressão `sign(x) * log1p(|x|)`.
    """
    if df.attrs.get("preprocessed_cont", False):
        return df

    for flag, prefixes_cfg in missing_masks.items():
        if flag in df.columns:
            prefixes = [prefixes_cfg] if isinstance(prefixes_cfg, str) else list(prefixes_cfg)
            cols = [c for c in continuous_features if any(c.startswith(pfx) for pfx in prefixes)]
            if cols:
                df.loc[df[flag] == 0, cols] = np.nan

    if "reg_dnn_moe_has_jet_pair" in df.columns:
        b1_p4_cols = [c for c in continuous_features if c in BJET1_P4_COLS]
        b1_aux_cols = [
            c for c in continuous_features if c.startswith("reg_dnn_moe_bjet1_") and c not in BJET1_P4_COLS
        ]
        if b1_p4_cols or b1_aux_cols:
            no_pair = df["reg_dnn_moe_has_jet_pair"] == 0
            if mask_bjet1_always_on_no_pair:
                b1_missing = no_pair
            elif "reg_dnn_moe_bjet1_e" in df.columns:
                b1_e = df["reg_dnn_moe_bjet1_e"].to_numpy(np.float64)
                b1_missing = no_pair & ((~np.isfinite(b1_e)) | (b1_e <= 0.0))
            else:
                b1_missing = pd.Series(False, index=df.index)

            if np.any(b1_missing):
                if b1_p4_cols:
                    # Preserva zero FÍSICO antes da padronização z-score: z = (0 - μ)/σ -> phys = z*σ + μ = 0.0
                    df.loc[b1_missing, b1_p4_cols] = 0.0
                if b1_aux_cols:
                    # Scores auxiliares de tagging ausentes viram NaN -> z = 0 após padronização
                    df.loc[b1_missing, b1_aux_cols] = np.nan

    for c in cov_cols:
        if c in df.columns:
            x = df[c].to_numpy(np.float32)
            df[c] = np.sign(x) * np.log1p(np.abs(x))

    df.attrs["preprocessed_cont"] = True
    return df


class FeatureScaler:
    """Padronizador z-score ajustado EXCLUSIVAMENTE no conjunto de treino (NaN -> 0 após padronizar)."""

    def __init__(self, features: list[str], mean: np.ndarray | None = None, std: np.ndarray | None = None):
        self.features = list(features)
        self.mean = mean
        self.std = std

    def fit(self, train_df: pd.DataFrame) -> "FeatureScaler":
        mean = np.array([np.nanmean(train_df[f].to_numpy(np.float64)) for f in self.features], dtype=np.float32)
        std = np.array([np.nanstd(train_df[f].to_numpy(np.float64)) for f in self.features], dtype=np.float32)
        std[(~np.isfinite(std)) | (std == 0.0)] = 1.0
        mean[~np.isfinite(mean)] = 0.0
        self.mean = mean
        self.std = std
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if self.mean is None or self.std is None:
            raise RuntimeError("FeatureScaler precisa ser ajustado (`fit`) ou carregado antes de `transform`.")
        x = df[self.features].to_numpy(np.float32)
        x = (x - self.mean) / self.std
        return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame({"mean": self.mean, "std": self.std}, index=self.features)

    def save_csv(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        self.to_dataframe().to_csv(p)

    @classmethod
    def load_csv(cls, path: str | Path) -> "FeatureScaler":
        df = pd.read_csv(path, index_col=0)
        return cls(
            features=df.index.tolist(),
            mean=df["mean"].to_numpy(np.float32),
            std=df["std"].to_numpy(np.float32),
        )


class CategoricalEncoder:
    """Mapeia valores inteiros discretos para `[0, vocab_size - 1)`, reservando `vocab_size - 1` para desconhecidos."""

    def __init__(self, known_values: list[int] | None = None):
        self.known_values = known_values
        self.value_to_index: dict[int, int] = {}
        self.vocab_size: int = 0

    def fit(self, values: pd.Series | np.ndarray) -> "CategoricalEncoder":
        uniq = set(np.round(np.asarray(values, np.float64)).astype(np.int64).tolist())
        if self.known_values is not None:
            uniq |= {int(v) for v in self.known_values}
        ordered = sorted(uniq)
        self.value_to_index = {int(v): i for i, v in enumerate(ordered)}
        self.vocab_size = len(ordered) + 1
        return self

    def transform(self, values: pd.Series | np.ndarray) -> np.ndarray:
        v = np.round(np.asarray(values, np.float64)).astype(np.int64)
        return (
            pd.Series(v)
            .map(self.value_to_index)
            .fillna(self.vocab_size - 1)
            .astype(np.int32)
            .to_numpy()
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "known_values": self.known_values,
            "value_to_index": {str(k): int(v) for k, v in self.value_to_index.items()},
            "vocab_size": int(self.vocab_size),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CategoricalEncoder":
        enc = cls(known_values=data.get("known_values"))
        enc.value_to_index = {int(k): int(v) for k, v in data["value_to_index"].items()}
        enc.vocab_size = int(data["vocab_size"])
        return enc


class CategoricalPreprocessor:
    """Agrupa os `CategoricalEncoder` das 7 variáveis categóricas da Tabela 29."""

    def __init__(self, categorical_features: list[str], domains: dict[str, list[int]] | None = None):
        self.categorical_features = list(categorical_features)
        self.domains = domains or {}
        self.encoders: dict[str, CategoricalEncoder] = {}
        self.vocab_sizes: dict[str, int] = {}

    def fit(self, train_df: pd.DataFrame) -> "CategoricalPreprocessor":
        self.encoders = {
            c: CategoricalEncoder(self.domains.get(c)).fit(train_df[c])
            for c in self.categorical_features
        }
        self.vocab_sizes = {
            short_cat_name(c): self.encoders[c].vocab_size
            for c in self.categorical_features
        }
        return self

    def transform(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        return {
            short_cat_name(c): self.encoders[c].transform(df[c]).reshape(-1, 1)
            for c in self.categorical_features
        }

    def unknown_fraction(self, encoded: dict[str, np.ndarray]) -> dict[str, float]:
        return {
            name: float((arr.ravel() == self.vocab_sizes[name] - 1).mean())
            for name, arr in encoded.items()
        }

    def save_json(
        self,
        path: str | Path,
        continuous_features: list[str] | None = None,
        kappa_norm: float | None = None,
        kappa_grid: list[float] | None = None,
    ) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "continuous_features": continuous_features,
            "categorical_features": self.categorical_features,
            "cat_vocab_sizes": self.vocab_sizes,
            "kappa_norm": kappa_norm,
            "kappa_grid": kappa_grid,
            "encoders": {c: self.encoders[c].to_dict() for c in self.categorical_features},
        }
        with open(p, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    @classmethod
    def load_json(cls, path: str | Path) -> "CategoricalPreprocessor":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        cat_feats = data["categorical_features"]
        obj = cls(categorical_features=cat_feats)
        for c in cat_feats:
            raw_enc = data["encoders"][c]
            if "value_to_index" in raw_enc:
                obj.encoders[c] = CategoricalEncoder.from_dict(raw_enc)
            else:
                # Compatibilidade retroativa com o formato config_encoders.json do notebook v3_6
                enc = CategoricalEncoder()
                enc.value_to_index = {int(k): int(v) for k, v in raw_enc.items()}
                enc.vocab_size = int(data["cat_vocab_sizes"][short_cat_name(c)])
                obj.encoders[c] = enc
        obj.vocab_sizes = {short_cat_name(c): obj.encoders[c].vocab_size for c in cat_feats}
        return obj


def make_inputs(
    x_cont: np.ndarray,
    x_cat: dict[str, np.ndarray],
    kappa_phys: float | np.ndarray,
    kappa_norm: float = 5.0,
    idx: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Monta o dicionário de tensores de entrada esperado pela rede Keras."""
    if idx is not None:
        x_cont = x_cont[idx]
        x_cat = {name: arr[idx] for name, arr in x_cat.items()}
    n = len(x_cont)
    k = np.broadcast_to(np.asarray(kappa_phys, dtype=np.float32), (n,)) / float(kappa_norm)
    d: dict[str, np.ndarray] = {"x_continuous": x_cont}
    for name, arr in x_cat.items():
        d[f"cat_{name}"] = arr
    d["kappa_lambda"] = np.ascontiguousarray(k.reshape(-1, 1), dtype=np.float32)
    return d


def get_lbn_column_indices(
    continuous_features: list[str],
    lbn_particles: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Retorna `(lbn_idx, other_idx)` separando os 4-vetores do LBN das demais features contínuas."""
    lbn_cols = [f"reg_dnn_moe_{p}_{c}" for p in lbn_particles for c in ("e", "px", "py", "pz")]
    lbn_idx = np.array([continuous_features.index(c) for c in lbn_cols], dtype=np.int32)
    lbn_set = set(lbn_idx.tolist())
    other_idx = np.array([i for i in range(len(continuous_features)) if i not in lbn_set], dtype=np.int32)
    return lbn_idx, other_idx


def check_four_vectors(
    x_cont: np.ndarray,
    x_cat: dict[str, np.ndarray],
    scaler: FeatureScaler,
    continuous_features: list[str],
    lbn_particles: list[str],
    mask_bjet1_without_pair: bool = False,
    n: int = 200_000,
    strict: bool = True,
    verbose: bool = True,
) -> pd.DataFrame:
    """Executa DIRETAMENTE a camada `FourVectorsFromFeatures` sobre os tensores normalizados para verificar:
    1) Zeragem exata `(0,0,0,0)` de `bjet2` (`has_jet_pair!=1`), `fatjet` (`has_fatjet!=1`) e `bjet1` em 0-jet,
       garantindo que a média de treino `μ` jamais vaze para a LBN;
    2) Preservação de `bjet1` em eventos 1-jet (`has_jet_pair!=1` com 1 AK4 real) e satisfação de
       `E^2 >= |p|^2 - 1 GeV^2` em todas as partículas presentes.
    """
    import tensorflow as tf

    from src.models.affine_layers import FourVectorsFromFeatures

    lbn_idx, _ = get_lbn_column_indices(continuous_features, lbn_particles)
    n_sub = min(int(n), len(x_cont))

    b1_slot = lbn_particles.index("bjet1") if "bjet1" in lbn_particles else None
    b2_slot = lbn_particles.index("bjet2") if "bjet2" in lbn_particles else None
    fj_slot = lbn_particles.index("fatjet") if "fatjet" in lbn_particles else None

    fv_layer = FourVectorsFromFeatures(
        idx=lbn_idx.tolist(),
        mean=scaler.mean[lbn_idx].tolist(),
        std=scaler.std[lbn_idx].tolist(),
        n_particles=len(lbn_particles),
        bjet1_slot=b1_slot,
        bjet2_slot=b2_slot,
        fatjet_slot=fj_slot,
        mask_bjet1_without_pair=mask_bjet1_without_pair,
        name="check_fv_layer",
    )

    x_sub_tf = tf.constant(x_cont[:n_sub], dtype=tf.float32)
    pair_arr = (
        x_cat["has_jet_pair"][:n_sub].astype(np.int32)
        if "has_jet_pair" in x_cat
        else np.ones((n_sub, 1), dtype=np.int32)
    )
    fat_arr = (
        x_cat["has_fatjet"][:n_sub].astype(np.int32)
        if "has_fatjet" in x_cat
        else np.ones((n_sub, 1), dtype=np.int32)
    )
    with tf.device("/CPU:0"):
        phys = fv_layer([x_sub_tf, tf.constant(pair_arr), tf.constant(fat_arr)]).numpy()

    raw_phys_unmasked = (x_cont[:n_sub][:, lbn_idx] * scaler.std[lbn_idx] + scaler.mean[lbn_idx]).reshape(
        -1, len(lbn_particles), 4
    )
    has_pair = pair_arr[:, 0] == 1
    has_fat = fat_arr[:, 0] == 1

    m2 = phys[..., 0] ** 2 - (phys[..., 1:] ** 2).sum(axis=-1)

    rows = []
    for k, name in enumerate(lbn_particles):
        if name == "fatjet":
            present_mask = has_fat
        elif name == "bjet2":
            present_mask = has_pair
        elif name == "bjet1":
            if mask_bjet1_without_pair:
                present_mask = has_pair
            else:
                # Presente se houver par AK4 OU se for evento 1-jet com energia física > 10 MeV antes da máscara
                present_mask = has_pair | (raw_phys_unmasked[:, k, 0] > 1e-2)
        else:
            present_mask = phys[:, k, 0] > 1e-2

        absent_mask = ~present_mask
        absent_max = float(np.abs(phys[absent_mask, k, :]).max()) if absent_mask.any() else 0.0
        ok = m2[present_mask, k] >= -1.0
        frac = float(ok.mean()) if len(ok) > 0 else 1.0
        rows.append(
            {
                "particula": name,
                "frac_fisica": frac,
                "n_presentes": int(present_mask.sum()),
                "n_ausentes": int(absent_mask.sum()),
                "max_abs_quando_ausente": absent_max,
            }
        )
        if verbose:
            print(
                f"  {name:9s}: {frac:.4f} com E² >= |p|² - 1 GeV² "
                f"(presentes={int(present_mask.sum()):,d}, ausentes={int(absent_mask.sum()):,d} | "
                f"max|p_μ| ausente={absent_max:.1e})"
            )
        if strict and (frac <= 0.99 or absent_max > 1e-5):
            raise AssertionError(
                f"{name}: falha na validação física via FourVectorsFromFeatures "
                f"(frac={frac:.4f}, absent_max={absent_max:.2e})."
            )
    return pd.DataFrame(rows)


@dataclass
class PreparedData:
    """Estrutura contendo splits, matrizes normalizadas, encoders e metadados dos arquivos."""

    splits: dict[str, pd.DataFrame]
    x_cont: dict[str, np.ndarray]
    x_cat: dict[str, dict[str, np.ndarray]]
    scaler: FeatureScaler
    cat_preprocessor: CategoricalPreprocessor
    file_info: pd.DataFrame
    quality_report: dict[str, Any]


def prepare_datasets_from_config(
    cfg: dict[str, Any],
    existing_checkpoints_dir: str | Path | None = None,
    save_checkpoints_dir: str | Path | None = None,
    verbose: bool = True,
) -> PreparedData:
    """Executa todo o pipeline de dados (Seções 3–5) a partir do dicionário de configuração."""
    feats_cfg = cfg["features"]
    cont_cols = feats_cfg["continuous_features"]
    cat_cols = feats_cfg["categorical_features"]

    df_all, file_info = load_all_parquets(
        parquet_dir=cfg["paths"]["parquet_dir"],
        eras=cfg["data"]["eras"],
        groups=cfg["data"]["groups"],
        columns_to_load=feats_cfg["columns_to_load"],
        weight_col=feats_cfg["weight_col"],
        kappa_map=cfg["physics"]["kappa_map"],
        max_events_per_file=cfg["data"]["max_events_per_file"],
        chunk_size=cfg["data"]["chunk_size"],
        seed=cfg["seed"],
        verbose=verbose,
    )

    df_all, quality_report = clean_and_check_data_quality(
        df=df_all,
        continuous_features=cont_cols,
        categorical_features=cat_cols,
        sentinels=feats_cfg.get("sentinels", [-99999.0, -9999.0, -999.0]),
        missing_masks=feats_cfg.get("missing_object_masks"),
        verbose=verbose,
    )

    splits = stratified_split(
        df_all=df_all,
        split_fractions=cfg["data"]["split_fractions"],
        kappa_grid=cfg["physics"]["kappa_grid"],
        seed=cfg["seed"],
        class_labels=cfg["physics"]["class_labels"],
        verbose=verbose,
    )
    del df_all

    for d in splits.values():
        apply_physical_preprocessing(
            df=d,
            continuous_features=cont_cols,
            cov_cols=feats_cfg.get("cov_cols", []),
            missing_masks=feats_cfg.get("missing_object_masks", {}),
            mask_bjet1_always_on_no_pair=bool(feats_cfg.get("mask_bjet1_always_on_no_pair", False)),
        )

    if existing_checkpoints_dir is not None:
        ckpt = Path(existing_checkpoints_dir)
        scaler = FeatureScaler.load_csv(ckpt / "normalization_train_only.csv")
        cat_prep = CategoricalPreprocessor.load_json(ckpt / "config_encoders.json")
    else:
        scaler = FeatureScaler(cont_cols).fit(splits["train"])
        cat_prep = CategoricalPreprocessor(
            categorical_features=cat_cols,
            domains=feats_cfg.get("categorical_domains", {}),
        ).fit(splits["train"])

    if save_checkpoints_dir is not None:
        sdir = Path(save_checkpoints_dir)
        scaler.save_csv(sdir / "normalization_train_only.csv")
        cat_prep.save_json(
            sdir / "config_encoders.json",
            continuous_features=cont_cols,
            kappa_norm=cfg["physics"]["kappa_norm"],
            kappa_grid=cfg["physics"]["kappa_grid"],
        )

    x_cont = {k: scaler.transform(d) for k, d in splits.items()}
    x_cat = {k: cat_prep.transform(d) for k, d in splits.items()}

    if verbose:
        zmax = np.abs(x_cont["train"]).max(axis=0)
        bad = pd.Series(zmax, index=cont_cols)
        high_z = bad[bad > 50].sort_values(ascending=False)
        print("Features com max|z| > 50 no treino:", high_z.to_dict() if len(high_z) else "nenhuma")
        unk = cat_prep.unknown_fraction(x_cat["test"])
        print("Vocabulários categóricos:", cat_prep.vocab_sizes)
        print("Fração no bucket 'desconhecido' (teste):", {k: f"{v:.2%}" for k, v in unk.items()})

    return PreparedData(
        splits=splits,
        x_cont=x_cont,
        x_cat=x_cat,
        scaler=scaler,
        cat_preprocessor=cat_prep,
        file_info=file_info,
        quality_report=quality_report,
    )


def load_and_clean_all_from_config(
    cfg: dict[str, Any],
    verbose: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Carrega todos os parquets, limpa sentinelas e aplica o pré-processamento físico uma única vez."""
    feats_cfg = cfg["features"]
    cont_cols = feats_cfg["continuous_features"]
    cat_cols = feats_cfg["categorical_features"]

    df_all, file_info = load_all_parquets(
        parquet_dir=cfg["paths"]["parquet_dir"],
        eras=cfg["data"]["eras"],
        groups=cfg["data"]["groups"],
        columns_to_load=feats_cfg["columns_to_load"],
        weight_col=feats_cfg["weight_col"],
        kappa_map=cfg["physics"]["kappa_map"],
        max_events_per_file=cfg["data"]["max_events_per_file"],
        chunk_size=cfg["data"]["chunk_size"],
        seed=cfg["seed"],
        verbose=verbose,
    )

    df_all, quality_report = clean_and_check_data_quality(
        df=df_all,
        continuous_features=cont_cols,
        categorical_features=cat_cols,
        sentinels=feats_cfg.get("sentinels", [-99999.0, -9999.0, -999.0]),
        missing_masks=feats_cfg.get("missing_object_masks"),
        verbose=verbose,
    )

    apply_physical_preprocessing(
        df=df_all,
        continuous_features=cont_cols,
        cov_cols=feats_cfg.get("cov_cols", []),
        missing_masks=feats_cfg.get("missing_object_masks", {}),
        mask_bjet1_always_on_no_pair=bool(feats_cfg.get("mask_bjet1_always_on_no_pair", False)),
    )
    return df_all, file_info, quality_report


def assign_stratified_kfold_ids(
    df_all: pd.DataFrame,
    n_folds: int = 5,
    seed: int = 42,
    verbose: bool = True,
) -> np.ndarray:
    """Atribui índices de fold `0..n_folds-1` estratificados por `(parquet_group, era)`."""
    if int(n_folds) < 3:
        raise ValueError(f"Esquema rotativo 3/1/1 exige n_folds >= 3; recebido n_folds={n_folds}.")

    strat = df_all["parquet_group"].astype(str) + "_" + df_all["era"].astype(str)
    skf = StratifiedKFold(n_splits=int(n_folds), shuffle=True, random_state=int(seed))
    fold_ids = np.empty(len(df_all), dtype=np.int32)
    dummy_x = np.zeros(len(df_all), dtype=np.int8)
    for k, (_, val_idx) in enumerate(skf.split(dummy_x, strat)):
        fold_ids[val_idx] = int(k)

    if verbose:
        counts = {int(k): int((fold_ids == k).sum()) for k in range(int(n_folds))}
        print(f"K-Fold estratificado ({n_folds} folds): eventos por fold = {counts}")
    return fold_ids


def build_fold_prepared_data(
    df_all: pd.DataFrame,
    fold_ids: np.ndarray,
    fold_idx: int,
    n_folds: int,
    cfg: dict[str, Any],
    existing_checkpoints_dir: str | Path | None = None,
    save_checkpoints_dir: str | Path | None = None,
    file_info: pd.DataFrame | None = None,
    quality_report: dict[str, Any] | None = None,
    verbose: bool = True,
) -> PreparedData:
    """Constrói `PreparedData` para um fold no esquema rotativo CMS 3/1/1:
    - test  = fold `fold_idx` (1/n_folds = 20% em 5-fold)
    - val   = fold `(fold_idx + 1) % n_folds` (1/n_folds = 20% em 5-fold)
    - train = demais folds ((n_folds - 2)/n_folds = 60% em 5-fold)

    Scaler e encoders são ajustados EXCLUSIVAMENTE no conjunto `train` do fold.
    """
    n_folds_i = int(n_folds)
    test_fold = int(fold_idx)
    val_fold = (test_fold + 1) % n_folds_i

    idx_te = np.where(fold_ids == test_fold)[0]
    idx_va = np.where(fold_ids == val_fold)[0]
    idx_tr = np.where((fold_ids != test_fold) & (fold_ids != val_fold))[0]

    f_te = 1.0 / n_folds_i
    f_va = 1.0 / n_folds_i
    f_tr = float(n_folds_i - 2) / n_folds_i

    def _slice(idx: np.ndarray, frac: float) -> pd.DataFrame:
        d = df_all.iloc[idx].copy().reset_index(drop=True)
        d["_orig_idx"] = idx.astype(np.int64)
        d["w_phys"] = d["w_phys"] / frac
        return d

    splits = {
        "train": _slice(idx_tr, f_tr),
        "val": _slice(idx_va, f_va),
        "test": _slice(idx_te, f_te),
    }

    kgrid_arr = np.asarray(cfg["physics"]["kappa_grid"], dtype=np.float32)
    class_labels = cfg["physics"]["class_labels"]
    for i, (split_name, d) in enumerate(splits.items()):
        add_eval_kappa(d, kgrid_arr, int(cfg["seed"]) + 1000 * test_fold + 100 + i)
        if verbose:
            cls_str = " | ".join(
                f"{class_labels[c]}={int((d['label'] == c).sum()):,d}" for c in class_labels
            )
            print(f"[Fold {test_fold}] {split_name:5s}: {len(d):>9,d} eventos | {cls_str}")

    feats_cfg = cfg["features"]
    cont_cols = feats_cfg["continuous_features"]
    cat_cols = feats_cfg["categorical_features"]

    if existing_checkpoints_dir is not None:
        ckpt = Path(existing_checkpoints_dir)
        scaler = FeatureScaler.load_csv(ckpt / "normalization_train_only.csv")
        cat_prep = CategoricalPreprocessor.load_json(ckpt / "config_encoders.json")
    else:
        scaler = FeatureScaler(cont_cols).fit(splits["train"])
        cat_prep = CategoricalPreprocessor(
            categorical_features=cat_cols,
            domains=feats_cfg.get("categorical_domains", {}),
        ).fit(splits["train"])

    if save_checkpoints_dir is not None:
        sdir = Path(save_checkpoints_dir)
        sdir.mkdir(parents=True, exist_ok=True)
        scaler.save_csv(sdir / "normalization_train_only.csv")
        cat_prep.save_json(
            sdir / "config_encoders.json",
            continuous_features=cont_cols,
            kappa_norm=cfg["physics"]["kappa_norm"],
            kappa_grid=cfg["physics"]["kappa_grid"],
        )
        fold_info = {
            "fold_idx": test_fold,
            "n_folds": n_folds_i,
            "val_fold": val_fold,
            "test_fold": test_fold,
            "f_tr": f_tr,
            "f_va": f_va,
            "f_te": f_te,
            "counts": {k: int(len(v)) for k, v in splits.items()},
        }
        with open(sdir / "fold_info.json", "w", encoding="utf-8") as f:
            json.dump(fold_info, f, indent=2)

    x_cont = {k: scaler.transform(d) for k, d in splits.items()}
    x_cat = {k: cat_prep.transform(d) for k, d in splits.items()}

    return PreparedData(
        splits=splits,
        x_cont=x_cont,
        x_cat=x_cat,
        scaler=scaler,
        cat_preprocessor=cat_prep,
        file_info=file_info if file_info is not None else pd.DataFrame(),
        quality_report=quality_report if quality_report is not None else {},
    )

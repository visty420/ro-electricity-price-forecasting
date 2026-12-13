"""Pregatirea datelor si construirea retelelor, comune pentru antrenare si Optuna.

Hiperparametrii fiecarei retele sunt un dictionar simplu (vezi DEFAULT_PARAMS),
ca sa poata fi salvati in JSON de Optuna si incarcati la antrenarea finala.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from torch import nn

from src.data.epf_datasets import load_epf_dataset, make_synthetic_dataset
from src.data.features import build_daily_dataset, build_sequence_dataset
from src.models.torch_models import MLP, LSTMForecaster

VALIDATION_SHARE = 0.1

DEFAULT_PARAMS = {
    "mlp": {"hidden": [256, 128], "dropout": 0.1, "lr": 1e-3, "batch_size": 32, "weight_decay": 1e-5},
    "lstm": {
        "hidden": 64,
        "num_layers": 1,
        "dropout": 0.1,
        "lr": 1e-3,
        "batch_size": 32,
        "weight_decay": 1e-5,
        "window_days": 7,
    },
}


@dataclass
class PreparedData:
    inputs: dict[str, tuple[np.ndarray, ...]]  # "train" / "val" / "test" -> intrarile retelei
    y: np.ndarray                              # (zile, 24) in EUR/MWh
    y_scaled: np.ndarray
    dates: pd.DatetimeIndex
    is_train: np.ndarray
    is_val: np.ndarray
    is_test: np.ndarray
    dims: dict
    scalers: dict = field(default_factory=dict)


def load_data(dataset: str, synthetic: bool) -> tuple[pd.DataFrame, pd.Timestamp, str]:
    if synthetic:
        df_train, df_test = make_synthetic_dataset()
        source = "synthetic"
    else:
        df_train, df_test = load_epf_dataset(dataset)
        source = dataset
    return pd.concat([df_train, df_test]), df_test.index[0], source


def split_masks(
    dates: pd.DatetimeIndex, test_start: pd.Timestamp, data_start: pd.Timestamp
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Antrenare / validare / test, strict cronologic.

    Validarea = ultimele 10% din zilele de dinaintea testului, calculate din
    seria completa, deci aceeasi perioada pentru orice fereastra a LSTM-ului.
    """
    days_before_test = (test_start - data_start).days
    val_start = test_start - pd.Timedelta(days=max(1, int(days_before_test * VALIDATION_SHARE)))
    is_test = np.asarray(dates >= test_start)
    is_val = np.asarray(dates >= val_start) & ~is_test
    is_train = ~is_test & ~is_val
    return is_train, is_val, is_test


def _by_split(arrays: tuple[np.ndarray, ...], masks: tuple[np.ndarray, ...]) -> dict:
    names = ("train", "val", "test")
    return {name: tuple(a[mask] for a in arrays) for name, mask in zip(names, masks)}


def prepare_data(kind: str, df: pd.DataFrame, test_start: pd.Timestamp, params: dict) -> PreparedData:
    """Construieste exemplele zilnice si le scaleaza doar cu statistici din antrenare."""
    if kind == "mlp":
        X, y, dates = build_daily_dataset(df)
        masks = split_masks(dates, test_start, df.index[0])
        x_scaler = StandardScaler().fit(X[masks[0]])
        arrays = (x_scaler.transform(X),)
        dims = {"n_inputs": X.shape[1]}
        scalers = {"x_scaler": x_scaler}
    elif kind == "lstm":
        sequences, static, y, dates = build_sequence_dataset(df, window_days=params["window_days"])
        masks = split_masks(dates, test_start, df.index[0])
        n_steps, n_feat = sequences.shape[1], sequences.shape[2]
        seq_scaler = StandardScaler().fit(sequences[masks[0]].reshape(-1, n_feat))
        static_scaler = StandardScaler().fit(static[masks[0]])
        arrays = (
            seq_scaler.transform(sequences.reshape(-1, n_feat)).reshape(-1, n_steps, n_feat),
            static_scaler.transform(static),
        )
        dims = {"n_step_features": n_feat, "n_static": static.shape[1]}
        scalers = {"seq_scaler": seq_scaler, "static_scaler": static_scaler}
    else:
        raise ValueError(f"Model necunoscut: {kind}")

    y_scaler = StandardScaler().fit(y[masks[0]])
    scalers["y_scaler"] = y_scaler
    return PreparedData(
        inputs=_by_split(arrays, masks),
        y=y,
        y_scaled=y_scaler.transform(y),
        dates=dates,
        is_train=masks[0],
        is_val=masks[1],
        is_test=masks[2],
        dims=dims,
        scalers=scalers,
    )


def build_model(kind: str, dims: dict, params: dict) -> nn.Module:
    if kind == "mlp":
        return MLP(n_inputs=dims["n_inputs"], hidden=tuple(params["hidden"]), dropout=params["dropout"])
    return LSTMForecaster(
        n_step_features=dims["n_step_features"],
        n_static=dims["n_static"],
        hidden=params["hidden"],
        num_layers=params["num_layers"],
        dropout=params["dropout"],
    )


def load_params(kind: str, params_file: str | None) -> dict:
    """Parametrii impliciti, suprascrisi de fisierul JSON salvat de Optuna (daca exista)."""
    params = dict(DEFAULT_PARAMS[kind])
    if params_file:
        saved = json.loads(Path(params_file).read_text(encoding="utf-8"))
        if saved.get("model") not in (None, kind):
            raise ValueError(f"Fisierul {params_file} e pentru modelul {saved['model']}, nu {kind}.")
        params.update(saved.get("params", saved))
    return params

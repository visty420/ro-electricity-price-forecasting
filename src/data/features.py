"""Transforma seria orara in exemple zilnice pentru modelele cu iesire multipla.

Fiecare exemplu e o zi D:
- intrari: preturile din D-1, D-2, D-7, variabilele exogene din D si D-1,
  ziua saptamanii (one-hot);
- iesire: cele 24 de preturi din ziua D.

Toate intrarile sunt cunoscute inainte de licitatia pentru ziua D: preturile
trecute sunt publicate, iar exogenele pentru D sunt prognoze, nu valori reale.
"""

import numpy as np
import pandas as pd

LAGS = (1, 2, 7)


def _daily(df: pd.DataFrame, column: str) -> np.ndarray:
    return df[column].to_numpy().reshape(-1, 24)


def build_daily_dataset(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    if len(df) % 24 != 0:
        raise ValueError("Seria trebuie sa aiba un numar intreg de zile a cate 24 de ore.")

    prices = _daily(df, "Price")
    exo1 = _daily(df, "Exogenous 1")
    exo2 = _daily(df, "Exogenous 2")
    dates = df.index[::24]

    X, y, index = [], [], []
    for d in range(max(LAGS), len(prices)):
        weekday = np.eye(7)[dates[d].dayofweek]
        features = [prices[d - lag] for lag in LAGS] + [exo1[d], exo2[d], exo1[d - 1], exo2[d - 1], weekday]
        X.append(np.concatenate(features))
        y.append(prices[d])
        index.append(dates[d])

    return np.array(X), np.array(y), pd.DatetimeIndex(index, name="Date")


def build_sequence_dataset(
    df: pd.DataFrame, window_days: int = 7
) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DatetimeIndex]:
    """Exemple pentru LSTM: ultimele `window_days` zile, ora cu ora.

    Pentru ziua D:
    - sequence: (window_days * 24, 3) = pret, exogena 1, exogena 2 din zilele D-window..D-1;
    - static: exogenele pentru ziua D (48 de valori) + ziua saptamanii (7);
    - y: cele 24 de preturi din ziua D.
    """
    if len(df) % 24 != 0:
        raise ValueError("Seria trebuie sa aiba un numar intreg de zile a cate 24 de ore.")

    hourly = df[["Price", "Exogenous 1", "Exogenous 2"]].to_numpy()
    exo1 = _daily(df, "Exogenous 1")
    exo2 = _daily(df, "Exogenous 2")
    prices = _daily(df, "Price")
    dates = df.index[::24]

    sequences, static, y, index = [], [], [], []
    for d in range(window_days, len(prices)):
        sequences.append(hourly[(d - window_days) * 24: d * 24])
        static.append(np.concatenate([exo1[d], exo2[d], np.eye(7)[dates[d].dayofweek]]))
        y.append(prices[d])
        index.append(dates[d])

    return np.array(sequences), np.array(static), np.array(y), pd.DatetimeIndex(index, name="Date")


def naive_weekly(df: pd.DataFrame, dates: pd.DatetimeIndex) -> np.ndarray:
    """Reperul naiv: pretul de acum o saptamana, la aceeasi ora."""
    prices = df["Price"]
    return np.array([prices.loc[d - pd.Timedelta(days=7): d - pd.Timedelta(days=7) + pd.Timedelta(hours=23)].to_numpy() for d in dates])

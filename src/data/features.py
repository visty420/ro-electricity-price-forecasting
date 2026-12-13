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


def naive_weekly(df: pd.DataFrame, dates: pd.DatetimeIndex) -> np.ndarray:
    """Reperul naiv: pretul de acum o saptamana, la aceeasi ora."""
    prices = df["Price"]
    return np.array([prices.loc[d - pd.Timedelta(days=7): d - pd.Timedelta(days=7) + pd.Timedelta(hours=23)].to_numpy() for d in dates])

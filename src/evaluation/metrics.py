"""Metrici de evaluare folosite in literatura de predictie a pretului energiei."""

import numpy as np


def mae(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def smape(y_true, y_pred) -> float:
    """sMAPE in procente; ignora punctele unde pretul real si cel prezis sunt ambele zero."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2
    mask = denom != 0
    return float(100 * np.mean(np.abs(y_true[mask] - y_pred[mask]) / denom[mask]))


def rmae(y_true, y_pred, y_naive) -> float:
    """MAE relativ fata de un model naiv (de ex. pretul de acum o saptamana).

    Sub 1 inseamna ca modelul bate reperul naiv.
    """
    return mae(y_true, y_pred) / mae(y_true, y_naive)

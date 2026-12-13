"""Seturi de date pentru experimente: cele publice din epftoolbox si unul fictiv.

Formatul e cel din epftoolbox: index orar 'Date', coloanele 'Price',
'Exogenous 1' (de regula prognoza de consum) si 'Exogenous 2'
(de regula prognoza de productie eoliana/solara sau consumul zonal).
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATASETS_DIR = Path(__file__).resolve().parents[2] / "data" / "epftoolbox"

# Piete disponibile in epftoolbox, cate 6 ani de date orare fiecare
EPF_DATASETS = ("NP", "PJM", "BE", "FR", "DE")


def load_epf_dataset(name: str = "NP", years_test: int = 2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Incarca un set public din epftoolbox (se descarca automat la prima rulare)."""
    from epftoolbox.data import read_data

    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    return read_data(path=str(DATASETS_DIR), dataset=name, years_test=years_test)


def make_synthetic_dataset(days: int = 3 * 365, test_days: int = 180, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Un set fictiv, in acelasi format, ca sa poti testa codul fara internet.

    Pretul depinde de consum (creste) si de productia regenerabila (scade),
    cu sezonalitate zilnica, saptamanala si anuala plus zgomot.
    """
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2021-01-01", periods=days * 24, freq="h", name="Date")
    hour = idx.hour.to_numpy()
    weekend = (idx.dayofweek.to_numpy() >= 5).astype(float)
    t = np.arange(len(idx))

    load = (
        1000
        + 200 * np.sin(2 * np.pi * (hour - 6) / 24)
        - 100 * weekend
        + 100 * np.sin(2 * np.pi * t / (24 * 365))
        + rng.normal(0, 30, len(idx))
    )
    solar_shape = np.clip(np.sin(np.pi * (hour - 6) / 12), 0, None)
    renewables = 300 * solar_shape * rng.uniform(0.5, 1.5, len(idx)) + rng.normal(0, 20, len(idx))
    price = 20 + 0.06 * load - 0.05 * renewables + rng.normal(0, 4, len(idx))

    df = pd.DataFrame({"Price": price, "Exogenous 1": load, "Exogenous 2": renewables}, index=idx)
    split = len(df) - test_days * 24
    return df.iloc[:split], df.iloc[split:]

"""ARIMA (cu variabile exogene) ca reper statistic clasic.

Abordarea standard din literatura pentru pretul day-ahead: 24 de modele,
cate unul pentru fiecare ora. Modelul pentru ora h vede seria zilnica a
pretului de la ora h si prognozele exogene pentru aceeasi ora.

Parametrii se estimeaza o singura data, pe perioada de antrenare. Pe test,
fiecare zi se prezice doar din informatia pana in ziua precedenta (predictie
cu un pas inainte), fara reestimare.

Exemple:
    python scripts/baseline_arima.py --synthetic
    python scripts/baseline_arima.py --dataset NP
    python scripts/baseline_arima.py --dataset NP --order 1 0 1 --seasonal-order 1 0 1 7
"""

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.arima.model import ARIMA

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.epf_datasets import EPF_DATASETS, load_epf_dataset, make_synthetic_dataset  # noqa: E402
from src.data.features import naive_weekly  # noqa: E402
from src.evaluation.report import evaluation_report  # noqa: E402


def hourly_series(df: pd.DataFrame, hour: int) -> tuple[pd.Series, pd.DataFrame]:
    """Seria zilnica a orei `hour`: pretul + exogenele din aceeasi ora."""
    rows = df[df.index.hour == hour]
    dates = pd.DatetimeIndex(rows.index.normalize(), freq="D")
    endog = pd.Series(rows["Price"].to_numpy(), index=dates)
    exog = pd.DataFrame(rows[["Exogenous 1", "Exogenous 2"]].to_numpy(), index=dates, columns=["exo1", "exo2"])
    return endog, exog


def main() -> None:
    parser = argparse.ArgumentParser(description="24 de modele ARIMAX, cate unul pe ora.")
    parser.add_argument("--dataset", default="NP", choices=EPF_DATASETS)
    parser.add_argument("--synthetic", action="store_true", help="Foloseste setul fictiv")
    parser.add_argument("--order", type=int, nargs=3, default=[2, 1, 2], metavar=("p", "d", "q"))
    parser.add_argument("--seasonal-order", type=int, nargs=4, default=[0, 0, 0, 0], metavar=("P", "D", "Q", "s"),
                        help="De ex. 1 0 1 7 pentru sezonalitate saptamanala")
    parser.add_argument("--no-exog", action="store_true", help="ARIMA simplu, fara variabile exogene")
    args = parser.parse_args()

    if args.synthetic:
        df_train, df_test = make_synthetic_dataset()
        source = "synthetic"
    else:
        df_train, df_test = load_epf_dataset(args.dataset)
        source = args.dataset
    df = pd.concat([df_train, df_test])
    n_train_days = len(df_train) // 24
    test_dates = df_test.index[::24]

    forecast = np.zeros((len(test_dates), 24))
    warnings.simplefilter("ignore", ConvergenceWarning)
    warnings.simplefilter("ignore", UserWarning)

    for hour in range(24):
        endog, exog = hourly_series(df, hour)
        exog = None if args.no_exog else exog
        model = ARIMA(
            endog.iloc[:n_train_days],
            exog=None if exog is None else exog.iloc[:n_train_days],
            order=tuple(args.order),
            seasonal_order=tuple(args.seasonal_order),
        )
        fitted = model.fit()
        # Aceiasi parametri, aplicati pe toata seria: fiecare zi de test e prezisa
        # doar din observatiile de pana in ziua precedenta.
        full = fitted.apply(endog, exog=exog)
        forecast[:, hour] = full.predict(start=n_train_days, end=len(endog) - 1).to_numpy()
        print(f"ora {hour:2d}: ARIMA{tuple(args.order)} estimat, AIC={fitted.aic:.1f}")

    real = df_test["Price"].to_numpy().reshape(-1, 24)
    naive = naive_weekly(df, test_dates)
    name = "ARIMA" if args.no_exog else "ARIMAX"

    print(f"\nTest pe {source}, {len(test_dates)} zile, de la {test_dates[0].date()}:")
    evaluation_report("Naiv (D-7)", real, naive, naive)
    evaluation_report(name, real, forecast, naive)

    out_file = ROOT / "data" / "processed" / f"arima_{source}_test.csv"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(forecast, index=test_dates, columns=[f"h{h}" for h in range(24)]).to_csv(out_file)
    print(f"\nPredictiile sunt in {out_file}")


if __name__ == "__main__":
    main()

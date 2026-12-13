"""LEAR din epftoolbox pe un set public, cu recalibrare zilnica.

Reproduce, pe o perioada scurta, protocolul din Lago et al. (2021):
pentru fiecare zi de test, modelul se reantreneaza pe ultimele N zile
si prezice cele 24 de preturi ale zilei urmatoare.

Exemple:
    python scripts/baseline_lear.py                       # Nord Pool, 30 de zile de test
    python scripts/baseline_lear.py --dataset PJM --days 60
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Mesajele informative ale TensorFlow (folosit intern de epftoolbox) nu ne ajuta aici
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.epf_datasets import EPF_DATASETS, load_epf_dataset  # noqa: E402
from src.data.features import naive_weekly  # noqa: E402
from src.evaluation.report import evaluation_report  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="LEAR (epftoolbox) cu recalibrare zilnica.")
    parser.add_argument("--dataset", default="NP", choices=EPF_DATASETS)
    parser.add_argument("--days", type=int, default=30, help="Cate zile de test (articolul foloseste 2 ani)")
    parser.add_argument("--calibration-years", type=int, default=2, help="Fereastra de recalibrare, in ani")
    args = parser.parse_args()

    from src.models.lear import CompatibleLEAR

    df_train, df_test = load_epf_dataset(args.dataset)
    df_test = df_test.iloc[: args.days * 24]
    calibration_window = 364 * args.calibration_years

    dates = df_test.index[::24]
    forecast = pd.DataFrame(index=dates, columns=[f"h{h}" for h in range(24)], dtype=float)
    model = CompatibleLEAR(calibration_window=calibration_window)

    for i, date in enumerate(dates, start=1):
        # Tot ce se stie inainte de ziua D; pretul din D e ascuns
        available = pd.concat([df_train, df_test.loc[: date + pd.Timedelta(hours=23)]])
        available.loc[date: date + pd.Timedelta(hours=23), "Price"] = np.nan
        prediction = model.recalibrate_and_forecast_next_day(
            df=available, next_day_date=date, calibration_window=calibration_window
        )
        forecast.loc[date] = np.asarray(prediction).ravel()
        print(f"[{i}/{len(dates)}] {date.date()} prezis")

    real = df_test["Price"].to_numpy().reshape(-1, 24)
    naive = naive_weekly(pd.concat([df_train, df_test]), dates)

    print(f"\nPiata {args.dataset}, {len(dates)} zile de test, de la {dates[0].date()}:")
    evaluation_report("Naiv (D-7)", real, naive, naive)
    evaluation_report("LEAR", real, forecast.to_numpy(), naive)

    out_dir = ROOT / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"lear_{args.dataset}_{args.days}d.csv"
    forecast.to_csv(out_file)
    print(f"\nPredictiile sunt in {out_file}")


if __name__ == "__main__":
    main()

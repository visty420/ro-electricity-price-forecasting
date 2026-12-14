"""Demo: aceeasi zi, aceleasi date de intrare, toate modelele, comparate cu pretul real.

Pentru ziua aleasa D, fiecare retea antrenata (models/mlp_<set>.pt, models/lstm_<set>.pt)
primeste aceleasi informatii disponibile inainte de licitatie: preturile din zilele
trecute si prognozele de consum/productie pentru ziua D. Rezultatul se afiseaza ora
cu ora langa pretul real. ARIMAX si LEAR apar si ei, din predictiile lor salvate
(data/processed/), daca ziua se afla in perioada pe care au fost rulate.

Exemple:
    python scripts/demo.py                      # o zi aleatoare din test, Nord Pool
    python scripts/demo.py --date 2017-06-15
    python scripts/demo.py --date 2018-01-10 --seed 3
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.epf_datasets import EPF_DATASETS  # noqa: E402
from src.data.features import build_daily_dataset, build_sequence_dataset, naive_weekly  # noqa: E402
from src.models.pipeline import build_model, load_data  # noqa: E402
from src.models.training import predict  # noqa: E402

WEEKDAYS_RO = ("luni", "marti", "miercuri", "joi", "vineri", "sambata", "duminica")
SAVED_PREDICTIONS = {"ARIMAX": "arima_{source}_test.csv", "LEAR": "lear_{source}_30d.csv"}


def load_checkpoint(kind: str, source: str) -> dict | None:
    path = ROOT / "models" / f"{kind}_{source}.pt"
    if not path.exists():
        print(f"  (lipseste {path.relative_to(ROOT)}; ruleaza intai train_torch.py --model {kind})")
        return None
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if "params" not in checkpoint:
        print(f"  ({path.name} e dintr-o versiune veche; reantreneaza cu train_torch.py --model {kind})")
        return None
    return checkpoint


def predict_mlp(checkpoint: dict, df: pd.DataFrame, date: pd.Timestamp) -> np.ndarray:
    X, _, dates = build_daily_dataset(df)
    row = dates.get_loc(date)
    x = checkpoint["x_scaler"].transform(X[row: row + 1])
    model = build_model("mlp", {"n_inputs": x.shape[1]}, checkpoint["params"])
    model.load_state_dict(checkpoint["state_dict"])
    return checkpoint["y_scaler"].inverse_transform(predict(model, (x,)))[0]


def predict_lstm(checkpoint: dict, df: pd.DataFrame, date: pd.Timestamp) -> np.ndarray:
    params = checkpoint["params"]
    sequences, static, _, dates = build_sequence_dataset(df, window_days=params["window_days"])
    row = dates.get_loc(date)
    seq_scaler, static_scaler = checkpoint["seq_scaler"], checkpoint["static_scaler"]
    n_steps, n_feat = sequences.shape[1], sequences.shape[2]
    seq = seq_scaler.transform(sequences[row: row + 1].reshape(-1, n_feat)).reshape(1, n_steps, n_feat)
    stat = static_scaler.transform(static[row: row + 1])
    model = build_model("lstm", {"n_step_features": n_feat, "n_static": stat.shape[1]}, params)
    model.load_state_dict(checkpoint["state_dict"])
    return checkpoint["y_scaler"].inverse_transform(predict(model, (seq, stat)))[0]


def saved_prediction(name: str, source: str, date: pd.Timestamp) -> np.ndarray | None:
    path = ROOT / "data" / "processed" / SAVED_PREDICTIONS[name].format(source=source)
    if not path.exists():
        return None
    saved = pd.read_csv(path, index_col=0, parse_dates=True)
    return saved.loc[date].to_numpy(dtype=float) if date in saved.index else None


def day_values(df: pd.DataFrame, date: pd.Timestamp, column: str) -> np.ndarray:
    return df.loc[date: date + pd.Timedelta(hours=23), column].to_numpy()


def print_inputs(df: pd.DataFrame, date: pd.Timestamp) -> None:
    def summary(values: np.ndarray) -> str:
        return f"medie {values.mean():7.2f}   min {values.min():7.2f}   max {values.max():7.2f}"

    print("Date de intrare comune (cunoscute inainte de licitatia pentru ziua prezisa):")
    for days_back in (1, 2, 7):
        past = date - pd.Timedelta(days=days_back)
        print(f"  Pret {past.date()} (D-{days_back}):        {summary(day_values(df, past, 'Price'))}  EUR/MWh")
    print(f"  Prognoza exogena 1 pentru D:     {summary(day_values(df, date, 'Exogenous 1'))}")
    print(f"  Prognoza exogena 2 pentru D:     {summary(day_values(df, date, 'Exogenous 2'))}")
    print(f"  Ziua saptamanii:                 {WEEKDAYS_RO[date.dayofweek]}\n")


def print_table(real: np.ndarray, predictions: dict[str, np.ndarray]) -> None:
    names = list(predictions)
    header = f"{'Ora':>5} | {'Real':>7} | " + " | ".join(f"{n:>8}" for n in names) + " | Cel mai aproape"
    print(header)
    print("-" * len(header))
    for hour in range(24):
        errors = {n: abs(predictions[n][hour] - real[hour]) for n in names if n != "Naiv"}
        closest = min(errors, key=errors.get)
        cells = " | ".join(f"{predictions[n][hour]:8.2f}" for n in names)
        print(f"{hour:02d}:00 | {real[hour]:7.2f} | {cells} | {closest}")
    print()


def print_summary(real: np.ndarray, predictions: dict[str, np.ndarray]) -> None:
    """Pretul mediu prezis vs. cel real pe zi, plus eroarea fiecarui model.

    Diferenta = prezis - real: pozitiva = modelul a supraestimat, negativa = a subestimat.
    """
    real_mean = real.mean()
    rows = []
    for name, values in predictions.items():
        errors = np.abs(values - real)
        rows.append((errors.mean(), name, values.mean(), errors.max(), int(errors.argmax())))

    print("Eroarea pe ziua aleasa (preturi medii pe zi, EUR/MWh):")
    header = f"  {'Model':<8} | {'Prezis':>7} | {'Real':>7} | {'Diferenta':>9} | {'MAE':>6} | Eroare maxima"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for mean_error, name, predicted_mean, max_error, worst in sorted(rows):
        difference = predicted_mean - real_mean
        print(f"  {name:<8} | {predicted_mean:7.2f} | {real_mean:7.2f} | {difference:+9.2f} | "
              f"{mean_error:6.2f} | {max_error:6.2f} la ora {worst:02d}:00")
    best = sorted(r for r in rows if r[1] != "Naiv")[0]
    print("\n  Diferenta = prezis - real: + inseamna ca modelul a supraestimat pretul, - ca l-a subestimat.")
    print(f"\nCel mai bun model pentru aceasta zi: {best[1]} (MAE {best[0]:.2f} EUR/MWh)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Demo: toate modelele pe aceeasi zi, fata de pretul real.")
    parser.add_argument("--dataset", default="NP", choices=EPF_DATASETS)
    parser.add_argument("--synthetic", action="store_true", help="Foloseste setul fictiv")
    parser.add_argument("--date", help="Ziua prezisa, YYYY-MM-DD (implicit: o zi aleatoare din test)")
    parser.add_argument("--seed", type=int, default=None, help="Pentru o zi aleatoare reproductibila")
    args = parser.parse_args()

    df, test_start, source = load_data(args.dataset, args.synthetic)
    test_days = df.loc[test_start:].index[::24]

    if args.date:
        date = pd.Timestamp(args.date)
        if date not in test_days:
            print(f"Ziua {date.date()} nu e in perioada de test ({test_days[0].date()} - {test_days[-1].date()}).")
            print("Modelele au vazut zilele de dinainte la antrenare, deci comparatia n-ar fi corecta.")
            return
    else:
        date = test_days[np.random.default_rng(args.seed).integers(len(test_days))]

    print(f"\n=== Demo: predictia pentru {date.date()} ({WEEKDAYS_RO[date.dayofweek]}), piata {source} ===\n")
    print_inputs(df, date)

    predictions: dict[str, np.ndarray] = {}
    print("Modele incarcate:")
    for kind, predictor in (("mlp", predict_mlp), ("lstm", predict_lstm)):
        checkpoint = load_checkpoint(kind, source)
        if checkpoint is not None:
            predictions[kind.upper()] = predictor(checkpoint, df, date)
            print(f"  {kind.upper()}: din models/{kind}_{source}.pt")
    for name in SAVED_PREDICTIONS:
        values = saved_prediction(name, source, date)
        if values is not None:
            predictions[name] = values
            print(f"  {name}: din predictiile salvate in data/processed/")
    predictions["Naiv"] = naive_weekly(df, pd.DatetimeIndex([date]))[0]
    print()

    if len(predictions) == 1:
        print("Niciun model antrenat gasit. Ruleaza intai train_torch.py si/sau baseline_arima.py.")
        return

    real = day_values(df, date, "Price")
    print_table(real, predictions)
    print_summary(real, predictions)


if __name__ == "__main__":
    main()

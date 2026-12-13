"""Antreneaza o retea PyTorch (MLP sau LSTM) si o evalueaza pe perioada de test.

Impartirea e strict cronologica:
- antrenare: zilele de dinainte de test, fara ultimele 10%;
- validare: ultimele 10% din zilele de antrenare (pentru oprirea timpurie);
- test: perioada de test a setului (2 ani pentru seturile epftoolbox).

Exemple:
    python scripts/train_torch.py --model mlp --synthetic
    python scripts/train_torch.py --model mlp --dataset NP
    python scripts/train_torch.py --model lstm --dataset NP --epochs 100
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.epf_datasets import EPF_DATASETS, load_epf_dataset, make_synthetic_dataset  # noqa: E402
from src.data.features import build_daily_dataset, build_sequence_dataset, naive_weekly  # noqa: E402
from src.evaluation.report import evaluation_report  # noqa: E402
from src.models.torch_models import MLP, LSTMForecaster  # noqa: E402
from src.models.training import predict, set_seed, train_model  # noqa: E402

VALIDATION_SHARE = 0.1


def split_masks(dates: pd.DatetimeIndex, test_start: pd.Timestamp) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    is_test = np.asarray(dates >= test_start)
    n_before_test = int((~is_test).sum())
    n_val = max(1, int(n_before_test * VALIDATION_SHARE))
    position = np.arange(len(dates))
    is_val = (position >= n_before_test - n_val) & ~is_test
    is_train = ~is_test & ~is_val
    return is_train, is_val, is_test


def prepare_mlp(df: pd.DataFrame, test_start: pd.Timestamp, hidden: list[int], dropout: float):
    X, y, dates = build_daily_dataset(df)
    is_train, is_val, is_test = split_masks(dates, test_start)

    x_scaler = StandardScaler().fit(X[is_train])
    X = x_scaler.transform(X)
    model = MLP(n_inputs=X.shape[1], hidden=tuple(hidden), dropout=dropout)
    inputs = {name: (X[mask],) for name, mask in (("train", is_train), ("val", is_val), ("test", is_test))}
    return model, inputs, y, dates, (is_train, is_val, is_test), {"x_scaler": x_scaler}


def prepare_lstm(df: pd.DataFrame, test_start: pd.Timestamp, hidden: int, layers: int, dropout: float, window_days: int):
    sequences, static, y, dates = build_sequence_dataset(df, window_days=window_days)
    is_train, is_val, is_test = split_masks(dates, test_start)

    n_steps, n_step_features = sequences.shape[1], sequences.shape[2]
    seq_scaler = StandardScaler().fit(sequences[is_train].reshape(-1, n_step_features))
    sequences = seq_scaler.transform(sequences.reshape(-1, n_step_features)).reshape(-1, n_steps, n_step_features)
    static_scaler = StandardScaler().fit(static[is_train])
    static = static_scaler.transform(static)

    model = LSTMForecaster(n_step_features=n_step_features, n_static=static.shape[1], hidden=hidden, num_layers=layers, dropout=dropout)
    inputs = {
        name: (sequences[mask], static[mask])
        for name, mask in (("train", is_train), ("val", is_val), ("test", is_test))
    }
    return model, inputs, y, dates, (is_train, is_val, is_test), {"seq_scaler": seq_scaler, "static_scaler": static_scaler}


def main() -> None:
    parser = argparse.ArgumentParser(description="Antrenare MLP / LSTM in PyTorch.")
    parser.add_argument("--model", choices=("mlp", "lstm"), default="mlp")
    parser.add_argument("--dataset", default="NP", choices=EPF_DATASETS)
    parser.add_argument("--synthetic", action="store_true", help="Foloseste setul fictiv")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--patience", type=int, default=30, help="Epoci fara imbunatatire pana la oprire")
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--hidden", type=int, nargs="+", default=None,
                        help="MLP: neuroni pe fiecare strat (implicit 256 128). LSTM: o singura valoare (implicit 64)")
    parser.add_argument("--lstm-layers", type=int, default=1)
    parser.add_argument("--window-days", type=int, default=7, help="LSTM: cate zile din trecut citeste")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    set_seed(args.seed)
    if args.synthetic:
        df_train, df_test = make_synthetic_dataset()
        source = "synthetic"
    else:
        df_train, df_test = load_epf_dataset(args.dataset)
        source = args.dataset
    df = pd.concat([df_train, df_test])
    test_start = df_test.index[0]

    if args.model == "mlp":
        hidden = args.hidden or [256, 128]
        model, inputs, y, dates, masks, scalers = prepare_mlp(df, test_start, hidden, args.dropout)
    else:
        hidden = (args.hidden or [64])[0]
        model, inputs, y, dates, masks, scalers = prepare_lstm(
            df, test_start, hidden, args.lstm_layers, args.dropout, args.window_days
        )
    is_train, is_val, is_test = masks

    y_scaler = StandardScaler().fit(y[is_train])
    y_scaled = y_scaler.transform(y)

    print(f"{args.model.upper()} pe {source}: {is_train.sum()} zile antrenare, {is_val.sum()} validare, {is_test.sum()} test")
    print(f"Parametri antrenabili: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}\n")

    model, history = train_model(
        model,
        inputs["train"], y_scaled[is_train],
        inputs["val"], y_scaled[is_val],
        epochs=args.epochs, lr=args.lr, batch_size=args.batch_size, patience=args.patience,
    )

    prediction = y_scaler.inverse_transform(predict(model, inputs["test"]))
    naive = naive_weekly(df, dates[is_test])

    print(f"\nTest pe {source}, {is_test.sum()} zile, de la {dates[is_test][0].date()}:")
    evaluation_report("Naiv (D-7)", y[is_test], naive, naive)
    evaluation_report(args.model.upper(), y[is_test], prediction, naive)

    out_dir = ROOT / "models"
    out_dir.mkdir(exist_ok=True)
    out_file = out_dir / f"{args.model}_{source}.pt"
    torch.save(
        {"state_dict": model.state_dict(), "args": vars(args), "y_scaler": y_scaler, **scalers, "history": history},
        out_file,
    )
    pd.DataFrame(prediction, index=dates[is_test], columns=[f"h{h}" for h in range(24)]).to_csv(
        ROOT / "data" / "processed" / f"{args.model}_{source}_test.csv"
    )
    print(f"\nModelul e salvat in {out_file}")


if __name__ == "__main__":
    main()

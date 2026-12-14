"""Antreneaza o retea PyTorch (MLP sau LSTM) si o evalueaza pe perioada de test.

Impartirea e strict cronologica:
- antrenare: zilele de dinainte de test, fara ultimele 10%;
- validare: ultimele 10% din zilele de antrenare (oprire timpurie);
- test: perioada de test a setului (2 ani pentru seturile epftoolbox).

Hiperparametrii vin, in ordine: valorile implicite din src/models/pipeline.py,
apoi fisierul JSON de la Optuna (--params-file), apoi optiunile din linia de comanda.

Exemple:
    python scripts/train_torch.py --model mlp --synthetic
    python scripts/train_torch.py --model mlp --dataset NP
    python scripts/train_torch.py --model lstm --dataset NP --params-file configs/best_params_lstm_NP.json
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.epf_datasets import EPF_DATASETS  # noqa: E402
from src.data.features import naive_weekly  # noqa: E402
from src.evaluation.report import evaluation_report  # noqa: E402
from src.models.pipeline import build_model, load_data, load_params, prepare_data  # noqa: E402
from src.models.training import get_device, predict, set_seed, train_model  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Antrenare MLP / LSTM in PyTorch.")
    parser.add_argument("--model", choices=("mlp", "lstm"), default="mlp")
    parser.add_argument("--dataset", default="NP", choices=EPF_DATASETS)
    parser.add_argument("--synthetic", action="store_true", help="Foloseste setul fictiv")
    parser.add_argument("--params-file", help="JSON cu parametrii gasiti de Optuna")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=30, help="Epoci fara imbunatatire pana la oprire")
    parser.add_argument("--seed", type=int, default=0)
    # Suprascrieri manuale (optionale)
    parser.add_argument("--hidden", type=int, nargs="+", help="MLP: neuroni pe fiecare strat (implicit 314). LSTM: o singura valoare (implicit 222)")
    parser.add_argument("--dropout", type=float)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--lstm-layers", type=int)
    parser.add_argument("--window-days", type=int, help="LSTM: cate zile din trecut citeste")
    args = parser.parse_args()

    params = load_params(args.model, args.params_file)
    overrides = {
        "hidden": (args.hidden if args.model == "mlp" else args.hidden[0]) if args.hidden else None,
        "dropout": args.dropout,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "weight_decay": args.weight_decay,
        "num_layers": args.lstm_layers,
        "window_days": args.window_days,
    }
    params.update({k: v for k, v in overrides.items() if v is not None and k in params})

    set_seed(args.seed)
    df, test_start, source = load_data(args.dataset, args.synthetic)
    data = prepare_data(args.model, df, test_start, params)
    model = build_model(args.model, data.dims, params)

    print(f"{args.model.upper()} pe {source}: {data.is_train.sum()} zile antrenare, "
          f"{data.is_val.sum()} validare, {data.is_test.sum()} test")
    print(f"Dispozitiv: {get_device()}  |  parametri antrenabili: "
          f"{sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print(f"Hiperparametri: {params}\n")

    model, history = train_model(
        model,
        data.inputs["train"], data.y_scaled[data.is_train],
        data.inputs["val"], data.y_scaled[data.is_val],
        epochs=args.epochs, patience=args.patience,
        lr=params["lr"], batch_size=params["batch_size"], weight_decay=params["weight_decay"],
    )

    y_scaler = data.scalers["y_scaler"]
    prediction = y_scaler.inverse_transform(predict(model, data.inputs["test"]))
    test_dates = data.dates[data.is_test]
    naive = naive_weekly(df, test_dates)

    print(f"\nTest pe {source}, {len(test_dates)} zile, de la {test_dates[0].date()}:")
    evaluation_report("Naiv (D-7)", data.y[data.is_test], naive, naive)
    evaluation_report(args.model.upper(), data.y[data.is_test], prediction, naive)

    out_dir = ROOT / "models"
    out_dir.mkdir(exist_ok=True)
    out_file = out_dir / f"{args.model}_{source}.pt"
    torch.save({"state_dict": model.state_dict(), "params": params, "args": vars(args),
                **data.scalers, "history": history}, out_file)
    pred_dir = ROOT / "data" / "processed"
    pred_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(prediction, index=test_dates, columns=[f"h{h}" for h in range(24)]).to_csv(
        pred_dir / f"{args.model}_{source}_test.csv"
    )
    print(f"\nModelul e salvat in {out_file}")


if __name__ == "__main__":
    main()

"""Cautarea hiperparametrilor cu Optuna pentru MLP sau LSTM.

Fiecare incercare (trial) antreneaza reteaua pe setul de antrenare si e notata
dupa MAE-ul pe validare, in EUR/MWh. Setul de test nu e folosit deloc aici:
il folosesti o singura data, la final, cu train_torch.py --params-file.

Incercarile slabe sunt oprite devreme (MedianPruner), iar studiul se salveaza
intr-o baza SQLite, deci poti opri scriptul si relua de unde a ramas.

Exemple:
    python scripts/tune_optuna.py --model mlp --synthetic --trials 10    # test rapid
    python scripts/tune_optuna.py --model mlp --dataset NP --trials 100
    python scripts/tune_optuna.py --model lstm --dataset NP --trials 50
Apoi:
    python scripts/train_torch.py --model mlp --dataset NP --params-file configs/best_params_mlp_NP.json
"""

import argparse
import json
import sys
from pathlib import Path

import optuna

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.epf_datasets import EPF_DATASETS  # noqa: E402
from src.evaluation.metrics import mae  # noqa: E402
from src.models.pipeline import build_model, load_data, prepare_data  # noqa: E402
from src.models.training import get_device, predict, set_seed, train_model  # noqa: E402


def suggest_params(trial: optuna.Trial, kind: str) -> dict:
    common = {
        "dropout": trial.suggest_float("dropout", 0.0, 0.5),
        "lr": trial.suggest_float("lr", 1e-4, 1e-2, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [16, 32, 64, 128]),
        "weight_decay": trial.suggest_float("weight_decay", 1e-7, 1e-3, log=True),
    }
    if kind == "mlp":
        n_layers = trial.suggest_int("n_layers", 1, 4)
        hidden = [trial.suggest_int(f"units_l{i}", 32, 512, log=True) for i in range(n_layers)]
        return {"hidden": hidden, **common}
    return {
        "hidden": trial.suggest_int("hidden", 16, 256, log=True),
        "num_layers": trial.suggest_int("num_layers", 1, 3),
        "window_days": trial.suggest_categorical("window_days", [3, 7, 14]),
        **common,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Optuna pentru MLP / LSTM.")
    parser.add_argument("--model", choices=("mlp", "lstm"), default="mlp")
    parser.add_argument("--dataset", default="NP", choices=EPF_DATASETS)
    parser.add_argument("--synthetic", action="store_true", help="Foloseste setul fictiv")
    parser.add_argument("--trials", type=int, default=50, help="Cate incercari in aceasta rulare")
    parser.add_argument("--timeout", type=int, default=None, help="Limita de timp, in secunde")
    parser.add_argument("--epochs", type=int, default=150, help="Epoci maxime per incercare")
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    df, test_start, source = load_data(args.dataset, args.synthetic)
    data_cache: dict[int | None, object] = {}

    def get_data(params: dict):
        key = params.get("window_days")  # pentru LSTM, setul depinde de fereastra
        if key not in data_cache:
            data_cache[key] = prepare_data(args.model, df, test_start, params)
        return data_cache[key]

    def objective(trial: optuna.Trial) -> float:
        set_seed(args.seed + trial.number)
        params = suggest_params(trial, args.model)
        data = get_data(params)
        model = build_model(args.model, data.dims, params)

        def report(epoch: int, val_loss: float) -> None:
            trial.report(val_loss, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        model, history = train_model(
            model,
            data.inputs["train"], data.y_scaled[data.is_train],
            data.inputs["val"], data.y_scaled[data.is_val],
            epochs=args.epochs, patience=args.patience,
            lr=params["lr"], batch_size=params["batch_size"], weight_decay=params["weight_decay"],
            verbose=False, on_epoch_end=report,
        )
        val_prediction = data.scalers["y_scaler"].inverse_transform(predict(model, data.inputs["val"]))
        val_mae = mae(data.y[data.is_val], val_prediction)
        trial.set_user_attr("params", params)
        trial.set_user_attr("epochs_run", len(history))
        return val_mae

    out_dir = ROOT / "models"
    out_dir.mkdir(exist_ok=True)
    storage = f"sqlite:///{(out_dir / 'optuna.db').as_posix()}"
    study = optuna.create_study(
        study_name=f"{args.model}_{source}",
        storage=storage,
        load_if_exists=True,
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=args.seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=20),
    )

    print(f"Optuna: {args.model.upper()} pe {source}, {args.trials} incercari noi, dispozitiv {get_device()}")
    print(f"Studiu salvat in {storage} (deja {len(study.trials)} incercari)\n")
    study.optimize(objective, n_trials=args.trials, timeout=args.timeout, gc_after_trial=True)

    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    pruned = [t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]
    best = study.best_trial
    print(f"\nIncercari: {len(completed)} complete, {len(pruned)} oprite devreme")
    print(f"Cel mai bun MAE pe validare: {best.value:.3f} EUR/MWh (incercarea #{best.number})")
    print(f"Parametri: {best.user_attrs['params']}")

    print("\nTop 5:")
    for t in sorted(completed, key=lambda t: t.value)[:5]:
        print(f"  #{t.number:<4} val MAE={t.value:.3f}  epoci={t.user_attrs.get('epochs_run')}  {t.user_attrs['params']}")

    result = {
        "model": args.model,
        "source": source,
        "best_val_mae": best.value,
        "trial": best.number,
        "n_complete": len(completed),
        "n_pruned": len(pruned),
        "params": best.user_attrs["params"],
    }
    config_dir = ROOT / "configs"
    config_dir.mkdir(exist_ok=True)
    out_file = config_dir / f"best_params_{args.model}_{source}.json"
    out_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nParametrii sunt salvati in {out_file}")


if __name__ == "__main__":
    main()

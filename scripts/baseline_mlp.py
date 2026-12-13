"""O retea neuronala simpla (MLP) care prezice toate cele 24 de ore odata.

Varianta minima a DNN-ului din Lago et al.: intrari = preturi D-1, D-2, D-7,
exogene D si D-1, ziua saptamanii; iesire = vectorul de 24 de preturi.
Impartirea e strict cronologica: antrenare pe trecut, test pe ce urmeaza.

Exemple:
    python scripts/baseline_mlp.py --synthetic        # date fictive, fara internet
    python scripts/baseline_mlp.py --dataset NP       # Nord Pool din epftoolbox
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.epf_datasets import EPF_DATASETS, load_epf_dataset, make_synthetic_dataset  # noqa: E402
from src.data.features import build_daily_dataset, naive_weekly  # noqa: E402
from src.evaluation.report import evaluation_report  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="MLP cu iesire multipla (24 de ore).")
    parser.add_argument("--dataset", default="NP", choices=EPF_DATASETS)
    parser.add_argument("--synthetic", action="store_true", help="Foloseste setul fictiv")
    parser.add_argument("--hidden", type=int, nargs="+", default=[128, 64], help="Neuroni pe straturile ascunse")
    args = parser.parse_args()

    if args.synthetic:
        df_train, df_test = make_synthetic_dataset()
        source = "set fictiv"
    else:
        df_train, df_test = load_epf_dataset(args.dataset)
        source = f"piata {args.dataset}"

    df = pd.concat([df_train, df_test])
    X, y, dates = build_daily_dataset(df)
    is_test = dates >= df_test.index[0]

    model = TransformedTargetRegressor(
        regressor=make_pipeline(
            StandardScaler(),
            MLPRegressor(hidden_layer_sizes=tuple(args.hidden), early_stopping=True, max_iter=500, random_state=0),
        ),
        transformer=StandardScaler(),
    )
    model.fit(X[~is_test], y[~is_test])
    prediction = model.predict(X[is_test])

    naive = naive_weekly(df, dates[is_test])
    print(f"\n{source}: {(~is_test).sum()} zile de antrenare, {is_test.sum()} zile de test")
    evaluation_report("Naiv (D-7)", y[is_test], naive, naive)
    evaluation_report("MLP", y[is_test], prediction, naive)


if __name__ == "__main__":
    main()

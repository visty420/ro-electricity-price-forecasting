"""Raport scurt de evaluare, acelasi pentru toate modelele."""

from src.evaluation.metrics import mae, rmae, rmse, smape


def evaluation_report(name: str, y_true, y_pred, y_naive) -> dict:
    result = {
        "model": name,
        "MAE": mae(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "sMAPE_%": smape(y_true, y_pred),
        "rMAE": rmae(y_true, y_pred, y_naive),
    }
    print(
        f"{name:<12} MAE={result['MAE']:.2f}  RMSE={result['RMSE']:.2f}  "
        f"sMAPE={result['sMAPE_%']:.2f}%  rMAE={result['rMAE']:.3f}"
    )
    return result

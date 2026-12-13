"""Descarca preturile day-ahead din Romania si le salveaza in data/raw/.

Exemplu:
    python scripts/fetch_ro_prices.py --start 2024-01-01 --end 2025-01-01 --hourly
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.entsoe_client import fetch_day_ahead_prices, to_hourly  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Descarca preturile day-ahead din Romania (ENTSO-E).")
    parser.add_argument("--start", required=True, help="Data de inceput, YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="Data de sfarsit (exclusiv), YYYY-MM-DD")
    parser.add_argument("--hourly", action="store_true", help="Agrega la medie orara")
    args = parser.parse_args()

    prices = fetch_day_ahead_prices(args.start, args.end)
    if args.hourly:
        prices = to_hourly(prices)

    out_dir = ROOT / "data" / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "hourly" if args.hourly else "native"
    out_file = out_dir / f"ro_day_ahead_{args.start}_{args.end}_{suffix}.csv"
    prices.to_csv(out_file, index_label="timestamp")

    print(f"Salvat {len(prices)} valori in {out_file}")
    print(prices.describe().round(2))


if __name__ == "__main__":
    main()

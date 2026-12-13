"""Descarcarea datelor pentru Romania din ENTSO-E Transparency Platform."""

import os

import pandas as pd
from dotenv import load_dotenv
from entsoe import EntsoePandasClient

COUNTRY_CODE = "RO"
TIMEZONE = "Europe/Bucharest"


def get_client() -> EntsoePandasClient:
    load_dotenv()
    api_key = os.getenv("ENTSOE_API_KEY")
    if not api_key or api_key.startswith("pune-aici"):
        raise RuntimeError(
            "Lipseste ENTSOE_API_KEY. Copiaza .env.example in .env si pune tokenul ENTSO-E."
        )
    return EntsoePandasClient(api_key=api_key)


def _period(start: str, end: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    return pd.Timestamp(start, tz=TIMEZONE), pd.Timestamp(end, tz=TIMEZONE)


def fetch_day_ahead_prices(start: str, end: str, client: EntsoePandasClient | None = None) -> pd.Series:
    """Preturile day-ahead pentru Romania, in EUR/MWh."""
    client = client or get_client()
    start_ts, end_ts = _period(start, end)
    prices = client.query_day_ahead_prices(COUNTRY_CODE, start=start_ts, end=end_ts)
    prices.name = "price_eur_mwh"
    return prices


def fetch_load_forecast(start: str, end: str, client: EntsoePandasClient | None = None) -> pd.DataFrame:
    """Prognoza de consum pentru ziua urmatoare, in MW."""
    client = client or get_client()
    start_ts, end_ts = _period(start, end)
    return client.query_load_forecast(COUNTRY_CODE, start=start_ts, end=end_ts)


def fetch_wind_solar_forecast(start: str, end: str, client: EntsoePandasClient | None = None) -> pd.DataFrame:
    """Prognoza de productie eoliana si solara pentru ziua urmatoare, in MW."""
    client = client or get_client()
    start_ts, end_ts = _period(start, end)
    return client.query_wind_and_solar_forecast(COUNTRY_CODE, start=start_ts, end=end_ts, psr_type=None)


def to_hourly(data: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    """Agrega datele la 15 minute (din oct. 2025) la medie orara."""
    return data.resample("1h").mean()

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date

import polars as pl


@dataclass(frozen=True)
class ForecastWindow:
    store_id: str
    item_id: str
    forecast_origin: date
    target_dates: Iterable[date]
    actual: Iterable[float]
    prediction: Iterable[float]


def predictions_to_frame(
    model_name: str, windows: Iterable[ForecastWindow]
) -> pl.DataFrame:
    """Build one row per forecast date from already aligned windows."""
    rows = []
    for window in windows:
        for target_date, actual, prediction in zip(
            window.target_dates, window.actual, window.prediction, strict=True
        ):
            rows.append({
                "model": model_name,
                "store_id": window.store_id,
                "item_id": window.item_id,
                "forecast_origin": window.forecast_origin,
                "target_date": target_date,
                "actual": actual,
                "prediction": prediction,
            })
    return pl.DataFrame(rows, schema={
        "model": pl.String,
        "store_id": pl.String,
        "item_id": pl.String,
        "forecast_origin": pl.Date,
        "target_date": pl.Date,
        "actual": pl.Float64,
        "prediction": pl.Float64,
    })

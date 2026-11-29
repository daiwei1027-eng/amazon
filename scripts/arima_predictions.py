from collections.abc import Iterable
from datetime import date

import numpy as np
import polars as pl

from etc.arima_dataset import ARIMADataset
from scripts.prediction_frame import ForecastWindow, predictions_to_frame


def arima_predictions_to_frame(
    dataset: ARIMADataset,
    target_parts: Iterable[dict[str, np.ndarray]],
    forecasts: Iterable[np.ndarray],
    *,
    forecast_origin: date,
) -> pl.DataFrame:
    """Attach series identifiers and dates to Statsmodels forecasts."""
    windows = (
        ForecastWindow(
            store_id=series["store_id"][0],
            item_id=series["item_id"][0],
            forecast_origin=forecast_origin,
            target_dates=target["date"].astype("datetime64[D]").tolist(),
            actual=target["units_sold"].tolist(),
            prediction=forecast.tolist(),
        )
        for series, target, forecast in zip(
            dataset.series, target_parts, forecasts, strict=True
        )
    )
    return predictions_to_frame("ARIMABaseline", windows)

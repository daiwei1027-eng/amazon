from contextlib import nullcontext
from datetime import date, datetime
from pathlib import Path
from scripts.mlflow_tracking import log_artifact_file
import mlflow
import numpy as np
import polars as pl
import torch

from etc.arima_dataset import ARIMADataset
from etc.losses import mae_loss, rmse_loss, wape_loss
from models.arima import ARIMABaseline
from scripts.split_arima import split_arima_by_time

def run_arima(
    sales: pl.DataFrame,
    *,
    train_end: date,
    validation_end: date,
    test_end: date,
criterion,
    horizon: int,
    order: tuple[int, int, int] = (1, 1, 1),
    logs_enable: bool = False,
    mlflow_config: dict | None = None,
) -> dict[str, float]:
    if type(horizon) is not int or horizon <= 0:
        raise ValueError("horizon must be a positive integer")
    if len(order) != 3:
        raise ValueError("order must contain p, d and q")
    for value in order:
        if type(value) is not int:
            raise TypeError("order values must be integers")
        if value < 0:
            raise ValueError("order values must be non-negative")

    dataset = ARIMADataset(sales)
    train_parts, validation_parts, test_parts = split_arima_by_time(dataset,train_end=train_end,validation_end=validation_end,test_end=test_end)
    run_name = f"ARIMA_{datetime.now():%Y%m%d_%H%M%S_%f}"
    checkpoint_dir = (
            Path(__file__).resolve().parents[1]
            / "data" / run_name / "checkpoints"
    )
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    if logs_enable:
        if mlflow_config is None:
            raise ValueError("mlflow_config is required when logging is enabled")
        mlflow_host = mlflow_config["host"]
        mlflow_port = mlflow_config["ports"]["tracking"]
        mlflow.set_tracking_uri(f"http://{mlflow_host}:{mlflow_port}")
        mlflow.set_experiment(f"retail-demand-forecasting")
    run_context = (
        mlflow.start_run(run_name=run_name)
        if logs_enable
        else nullcontext()
    )
    model_name = ARIMABaseline.__name__
    with run_context:
        params = {
            "model": model_name,
            "criterion": criterion.__name__.removesuffix("_loss"),
        "train_end": train_end,
        "validation_end": validation_end,
        "test_end": test_end,
        "horizon": horizon,
        "order": order,}
        if logs_enable:
            mlflow.log_params(params)
        all_predictions = []
        all_targets = []
        for index, (train_sample, validation_sample) in enumerate(
                zip(train_parts, validation_parts, strict=True)
        ):
            history = train_sample["units_sold"]
            target = validation_sample["units_sold"]

            if len(history) == 0:
                raise ValueError("Training history must not be empty")
            if len(target) != horizon:
                raise ValueError("Validation target length must match horizon")

            model = ARIMABaseline(horizon=horizon, order=order)
            model.fit(history)
            series = dataset.series[index]
            store_id = series["store_id"][0]
            item_id = series["item_id"][0]
            model_path = checkpoint_dir / f"{store_id}__{item_id}.pkl"
            model.fitted_result.save(str(model_path))
            if logs_enable:
                log_artifact_file(model_path, artifact_path="checkpoints")
            prediction = model.predict()
            all_predictions.append(prediction)
            all_targets.append(target)
        if not all_predictions:
            raise ValueError("No predictions available")
        predictions = torch.as_tensor(
            np.stack(all_predictions), dtype=torch.float32
        )
        targets = torch.as_tensor(
            np.stack(all_targets), dtype=torch.float32
        )

        if not torch.isfinite(predictions).all() or not torch.isfinite(targets).all():
            raise ValueError("Predictions and targets must be finite")

        valid_loss = criterion(predictions, targets).item()
        metric_name = criterion.__name__.removesuffix("_loss").lower()

        if logs_enable:
            mlflow.log_metric(f"valid_{metric_name}", valid_loss)
        print(f"Valid {metric_name.upper()}: {valid_loss:.6f}")
    return {metric_name: valid_loss}


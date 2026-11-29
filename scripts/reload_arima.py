from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import torch
import yaml
from statsmodels.tsa.arima.model import ARIMAResults
from tqdm import tqdm

from etc.arima_dataset import ARIMADataset
from etc.losses import mae_loss, rmse_loss, wape_loss
from scripts.arima_predictions import arima_predictions_to_frame
from scripts.split_arima import split_arima_by_time


RUN_NAME = "ARIMA_20261109_130137_643863"


def main() -> dict[str, float]:
    project_root = Path(__file__).resolve().parents[1]
    config_path = project_root / "configs" / "default.yaml"
    with config_path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)

    checkpoint_dir = (
        project_root / config["data"]["directory"]
        / RUN_NAME / "checkpoints"
    )
    if not checkpoint_dir.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint_dir}")

    data_path = (
        project_root / config["data"]["directory"]
        / config["features"]["directory"] / config["features"]["filename"]
    )
    sales = pl.read_parquet(data_path)
    horizon = config["train"]["arima"]["horizon"]
    if type(horizon) is not int or horizon <= 0:
        raise ValueError("horizon must be a positive integer")
    train_end = date.fromisoformat(config["split"]["train_end"])
    validation_end = date.fromisoformat(config["split"]["validation_end"])
    test_end = date.fromisoformat(config["split"]["test_end"])
    dataset = ARIMADataset(sales)
    train_parts, validation_parts, _ = split_arima_by_time(
        dataset, train_end, validation_end, test_end
    )

    model_paths = []
    for series in dataset.series:
        store_id = series["store_id"][0]
        item_id = series["item_id"][0]
        model_path = checkpoint_dir / f"{store_id}__{item_id}.pkl"
        if not model_path.is_file():
            raise FileNotFoundError(f"ARIMA model not found: {model_path}")
        model_paths.append(model_path)
    if set(checkpoint_dir.glob("*.pkl")) != set(model_paths):
        raise ValueError("Saved model series do not match the current dataset")

    expected_dates = (
        np.datetime64(train_end)
        + np.arange(1, horizon + 1).astype("timedelta64[D]")
    )
    all_predictions = []
    all_targets = []
    samples = zip(train_parts, validation_parts, model_paths, strict=True)
    for train_sample, validation_sample, model_path in tqdm(
        samples, total=len(model_paths), desc="Reload ARIMA"
    ):
        history = train_sample["units_sold"]
        target = validation_sample["units_sold"]
        if len(history) == 0 or train_sample["date"][-1] != np.datetime64(train_end):
            raise ValueError(f"Training history must end on train_end: {model_path.name}")
        if target.shape != (horizon,) or not np.array_equal(
            validation_sample["date"], expected_dates
        ):
            raise ValueError(f"Validation dates must match horizon: {model_path.name}")

        fitted_result = ARIMAResults.load(str(model_path))
        saved_history = np.asarray(fitted_result.model.endog).reshape(-1)
        if not np.array_equal(saved_history, history):
            raise ValueError(f"Saved training history differs from current data: {model_path.name}")
        prediction = np.asarray(fitted_result.forecast(steps=horizon))
        if prediction.shape != target.shape:
            raise ValueError(f"Prediction shape does not match target: {model_path.name}")
        all_predictions.append(prediction)
        all_targets.append(target)

    predictions = torch.as_tensor(np.stack(all_predictions), dtype=torch.float32)
    targets = torch.as_tensor(np.stack(all_targets), dtype=torch.float32)
    if not torch.isfinite(predictions).all() or not torch.isfinite(targets).all():
        raise ValueError("Predictions and targets must be finite")
    loss_functions = {"MAE": mae_loss, "RMSE": rmse_loss, "WAPE": wape_loss}
    results = {
        name: criterion(predictions, targets).item()
        for name, criterion in loss_functions.items()
    }

    predictions_df = arima_predictions_to_frame(
        dataset, validation_parts, all_predictions, forecast_origin=train_end
    )

    print("Run:", RUN_NAME)
    print("Loaded models:", len(model_paths))
    for name, value in results.items():
        print(f"{name}: {value:.6f}")
    print("Validation predictions:")
    print(predictions_df.head())
    return results


if __name__ == "__main__":
    main()

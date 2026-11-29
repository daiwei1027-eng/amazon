from datetime import date
from pathlib import Path

import polars as pl
import torch
import yaml

from etc.losses import mae_loss, rmse_loss, wape_loss
from models.SeasonNaive import SeasonalNaiveBaseline
from scripts.create_dataloader import create_dataloader
from scripts.create_dataset import create_dataset
from scripts.evaluate import evaluate
from scripts.forecast_predictions import collect_window_predictions
from scripts.split_m5 import split_dataset_by_time


def main() -> dict[str, float]:
    project_root = Path(__file__).resolve().parents[1]
    with (project_root / "configs/default.yaml").open(encoding="utf-8") as file:
        config = yaml.safe_load(file)

    data_path = (
        project_root / config["data"]["directory"]
        / config["features"]["directory"] / config["features"]["filename"]
    )
    sales = pl.read_parquet(data_path)
    train_config = config["train"]
    horizon = train_config["horizon"]
    dataset = create_dataset(
        sales,
        train_config["lookback"],
        horizon,
        feature_columns=None,
        warm_up=config["features"]["warm_up"],
    )
    _, valid_dataset, test_dataset = split_dataset_by_time(
        dataset,
        train_end=date.fromisoformat(config["split"]["train_end"]),
        validation_end=date.fromisoformat(config["split"]["validation_end"]),
        test_end=date.fromisoformat(config["split"]["test_end"]),
    )
    valid_dataloader = create_dataloader(
        valid_dataset, train_config["valid_batch_size"], shuffle=False
    )
    test_dataloader = create_dataloader(
        test_dataset, train_config["test_batch_size"], shuffle=False
    )
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = SeasonalNaiveBaseline(
        horizon=horizon, season_length=train_config["season_length"]
    ).to(device)
    loss_functions = {"MAE": mae_loss, "RMSE": rmse_loss, "WAPE": wape_loss}
    results = {
        name: evaluate(model, device, valid_dataloader, criterion)
        for name, criterion in loss_functions.items()
    }
    print("Model:", model.__class__.__name__)
    for name, value in results.items():
        print(f"{name}: {value:.6f}")
    test_results = {
        name: evaluate(model, device, test_dataloader, criterion)
        for name, criterion in loss_functions.items()
    }
    for name, value in test_results.items():
        print(f"TEST:{name}: {value:.6f}")
    predictions_df = collect_window_predictions(model, device, test_dataloader)
    print(predictions_df.head())
    return results


if __name__ == "__main__":
    main()

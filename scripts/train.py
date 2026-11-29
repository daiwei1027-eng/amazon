from contextlib import nullcontext
from datetime import date, datetime
from pathlib import Path
import random

import mlflow
import numpy as np
import polars as pl
import torch
import yaml
from torch.utils.tensorboard import SummaryWriter

from etc.losses import mae_loss, rmse_loss, wape_loss
from etc.tft_dataset import TFTDataset
from models.baseline import NaiveBaseline
from models.lstm import LSTM
from models.SeasonNaive import SeasonalNaiveBaseline
from models.tft import TFT
from scripts.create_dataloader import create_dataloader
from scripts.create_dataset import create_dataset
from scripts.evaluate import evaluate
from scripts.mlflow_tracking import log_artifact_file
from scripts.run_arima import run_arima
from scripts.split_m5 import split_dataset_by_time
from scripts.train_one_epoch import train_one_epoch


def fit(
    model,
    device,
    train_dataloader,
    valid_dataloader,
    criterion,
    epochs: int,
    *,
    optimizer=None,
writer: SummaryWriter | None = None,
        patience: int|None = None,
        checkpoint_path:Path | None = None,
        checkpoint_interval:int|None = None,
        logs_enable:bool|None = None,
):
    metric_name = criterion.__name__.removesuffix("_loss").upper()
    if epochs <= 0:
        raise ValueError("epochs must be positive")
    if patience is not None and patience <= 0:
        raise ValueError("patience must be positive")

    if checkpoint_interval is not None:
        if checkpoint_interval <= 0:
            raise ValueError("checkpoint_interval must be positive")
        if checkpoint_path is None:
            raise ValueError(
                "checkpoint_path is required for periodic checkpoints"
            )

    if checkpoint_path is not None:
        checkpoint_path.mkdir(parents=True, exist_ok=True)

    if optimizer is None:
        valid_loss = evaluate(
            model, device, valid_dataloader, criterion
        )
        if writer is not None:
            writer.add_scalar(
                f"{metric_name}/valid", valid_loss, global_step=0
            )
        if logs_enable:
            mlflow.log_metric(
                key=f"valid_{metric_name.lower()}",
                value=valid_loss,
                step=0,
            )

        return None, valid_loss
    best_loss = float("inf")
    best_epoch = 0
    best_train_loss = None
    bad_epochs = 0
    for epoch in range(epochs):
        train_loss = train_one_epoch(
            model,
            device,
            train_dataloader,
            criterion,
            optimizer=optimizer,
            logs_enable=logs_enable,
            epoch_num=epoch+1,
        )
        valid_loss = evaluate(
            model, device, valid_dataloader, criterion
        )
        if logs_enable:
            mlflow.log_metric(
                key=f"valid_{metric_name.lower()}",
                value=valid_loss,
                step=epoch + 1,
            )
        if valid_loss < best_loss:
            best_loss = valid_loss
            best_epoch = epoch + 1
            best_train_loss = train_loss
            bad_epochs = 0

            if checkpoint_path is not None:
                torch.save(
                    {
                        "epoch": best_epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "train_loss": best_train_loss,
                        "valid_loss": best_loss,
                        "metric_name": metric_name,
                    },
                    checkpoint_path / "best.pt",
                )
                if logs_enable:
                    log_artifact_file(
                        checkpoint_path / "best.pt",
                        artifact_path="checkpoints",
                    )
        else:
            bad_epochs += 1
        if writer is not None:
            writer.add_scalar(
                f"{metric_name}/train", train_loss, epoch + 1
            )
            writer.add_scalar(
                f"{metric_name}/valid", valid_loss, epoch + 1
            )
        if (
                checkpoint_interval is not None
                and (epoch + 1) % checkpoint_interval == 0
        ):
            checkpoint = {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "train_loss": train_loss,
                "valid_loss": valid_loss,
                "metric_name": metric_name,

            }
            save_index = (epoch + 1) // checkpoint_interval
            checkpoint_file = (
                    checkpoint_path / f"checkpoint_{save_index:04d}.pt"
            )
            torch.save(checkpoint, checkpoint_file)
            if logs_enable :
                log_artifact_file(
                    checkpoint_file,
                    artifact_path="checkpoints",
                )
        print(
            f"Epoch {epoch + 1}/{epochs} "
            f"train_{metric_name}={train_loss:.6f} "
            f"valid_{metric_name}={valid_loss:.6f}"
        )
        if patience is not None and bad_epochs >= patience:
            print(
                f"Early stopping at epoch {epoch + 1}; "
                f"best epoch={best_epoch}, "
                f"best_valid_loss={best_loss:.6f}"
            )
            break
    return  valid_loss


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    config_path = project_root / "configs" / "default.yaml"
    with config_path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)

    data_config = config["data"]
    feature_config = config["features"]
    split_config = config["split"]
    train_config = config["train"]

    model_key = train_config["model"]
    if model_key not in {"naive", "seasonal_naive", "lstm", "tft", "arima"}:
        raise ValueError(f"Unsupported model: {model_key}")
    loss_functions = {
        "mae": mae_loss,
        "rmse": rmse_loss,
        "wape": wape_loss,
    }
    criterion_name = train_config["criterion"]
    if criterion_name not in loss_functions:
        raise ValueError(f"Unsupported criterion: {criterion_name}")
    criterion = loss_functions[criterion_name]

    seed = train_config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    logs_enable = train_config["logs_enable"]
    mlflow_config = config["services"]["mlflow"] if logs_enable else None
    train_end = date.fromisoformat(split_config["train_end"])
    validation_end = date.fromisoformat(split_config["validation_end"])
    test_end = date.fromisoformat(split_config["test_end"])
    data_path = (
        project_root / data_config["directory"]
        / feature_config["directory"] / feature_config["filename"]
    )
    sales = pl.read_parquet(data_path)

    # ARIMA 使用独立的逐序列拟合流程。
    if model_key == "arima":
        arima_config = train_config["arima"]
        run_arima(
            sales,
            criterion=criterion,
            train_end=train_end,
            validation_end=validation_end,
            test_end=test_end,
            horizon=arima_config["horizon"],
            order=tuple(arima_config["order"]),
            logs_enable=logs_enable,
            mlflow_config=mlflow_config,
        )
        return

    # 其余模型共用窗口、DataLoader 和 fit。
    lookback = train_config["lookback"]
    horizon = train_config["horizon"]
    warm_up = feature_config["warm_up"]
    train_batch_size = train_config["train_batch_size"]
    valid_batch_size = train_config["valid_batch_size"]
    epochs = train_config["epochs"]
    patience = train_config["patience"]
    checkpoint_interval = train_config["checkpoint_interval"]
    checkpoint_directory = train_config["checkpoint_directory"]

    model_params = {}
    if model_key == "tft":
        model_config = train_config["tft"]
        observed_features = model_config["history_observed_features"]
        known_features = model_config["known_future_features"]
        static_features = model_config["static_features"]
        static_mappings = {}
        for name in static_features:
            values = sorted(sales[name].unique().to_list())
            static_mappings[name] = {
                value: index for index, value in enumerate(values)
            }
        static_cardinalities = {
            name: len(mapping) for name, mapping in static_mappings.items()
        }
        feature_columns = observed_features + known_features
        sales_dataset = TFTDataset(
            sales,
            lookback,
            horizon,
            history_observed_features=observed_features,
            known_future_features=known_features,
            static_mappings=static_mappings,
            warmup=warm_up,
        )
        model_params = {
            "hidden_size": model_config["hidden_size"],
            "num_layers": model_config["num_layers"],
            "dropout": model_config.get("dropout", 0.0),
            "num_heads": model_config.get("num_heads", 1),
        }
        model = TFT(
            horizon=horizon,
            num_observed_features=len(observed_features),
            num_known_features=len(known_features),
            static_cardinalities=static_cardinalities,
            **model_params,
        )
        model_params.update({
            "history_observed_features": ",".join(observed_features),
            "known_future_features": ",".join(known_features),
            "static_features": ",".join(static_features),
        })
    else:
        feature_columns = (
            train_config["lstm"]["feature_columns"]
            if model_key == "lstm" else None
        )
        sales_dataset = create_dataset(
            sales,
            lookback,
            horizon,
            feature_columns=feature_columns,
            warm_up=warm_up,
        )
        if model_key == "lstm":
            model_config = train_config["lstm"]
            model_params = {
                "hidden_size": model_config["hidden_size"],
                "num_layers": model_config["num_layers"],
            }
            model = LSTM(
                horizon=horizon,
                input_size=len(feature_columns) if feature_columns is not None else 1,
                **model_params,
            )
        elif model_key == "seasonal_naive":
            model_params = {"season_length": train_config["season_length"]}
            model = SeasonalNaiveBaseline(horizon=horizon, **model_params)
        else:
            model = NaiveBaseline(horizon)

    input_size = len(feature_columns) if feature_columns is not None else 1
    train_dataset, valid_dataset, _ = split_dataset_by_time(
        sales_dataset, train_end, validation_end, test_end
    )
    train_dataloader = create_dataloader(
        train_dataset, train_batch_size, shuffle=True
    )
    valid_dataloader = create_dataloader(
        valid_dataset, valid_batch_size, shuffle=False
    )
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    optimizer = None
    optimizer_params = {}
    if model_key in {"lstm", "tft"}:
        optimizer_config = train_config["optimizer"]
        optimizer_params = {
            "lr": optimizer_config["lr"],
            "weight_decay": optimizer_config["weight_decay"],
        }
        optimizer = torch.optim.AdamW(model.parameters(), **optimizer_params)

    model_name = model.__class__.__name__
    run_name = f"{model_name}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    log_dir = project_root / "logs" / "tensorboard" / run_name
    checkpoint_path = (
        project_root / data_config["directory"] / run_name / checkpoint_directory
    )
    if logs_enable:
        mlflow_host = mlflow_config["host"]
        mlflow_port = mlflow_config["ports"]["tracking"]
        mlflow.set_tracking_uri(f"http://{mlflow_host}:{mlflow_port}")
        mlflow.set_experiment("retail-demand-forecasting")
    run_context = (
        mlflow.start_run(run_name=run_name)
        if logs_enable else nullcontext()
    )
    with run_context:
        with SummaryWriter(log_dir=str(log_dir)) as writer:
            if logs_enable:
                params = {
                    "model": model_name,
                    "criterion": criterion.__name__.removesuffix("_loss"),
                    "input_features": (
                        ",".join(feature_columns)
                        if feature_columns is not None else "units_sold"
                    ),
                    "input_size": input_size,
                    "warm_up": warm_up,
                    "lookback": lookback,
                    "horizon": horizon,
                    "train_batch_size": train_batch_size,
                    "valid_batch_size": valid_batch_size,
                    "epochs_limit": epochs,
                    "patience": patience,
                    "checkpoint_interval": checkpoint_interval,
                    "optimizer": (
                        optimizer.__class__.__name__
                        if optimizer is not None else "none"
                    ),
                    "data_file": str(data_path),
                    "train_end": train_end.isoformat(),
                    "validation_end": validation_end.isoformat(),
                    "test_end": test_end.isoformat(),
                    "sampling_seed": data_config["sampling"]["seed"],
                    "training_seed": seed,
                    **model_params,
                    **optimizer_params,
                }
                mlflow.log_params(params)
            _, valid_loss = fit(
                model,
                device,
                train_dataloader,
                valid_dataloader,
                criterion,
                epochs=epochs,
                optimizer=optimizer,
                writer=writer,
                checkpoint_path=checkpoint_path,
                checkpoint_interval=checkpoint_interval,
                patience=patience,
                logs_enable=logs_enable,
            )

    print(f"Valid Loss: {valid_loss:.6f}")


if __name__ == "__main__":
    main()

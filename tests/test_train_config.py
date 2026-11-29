from contextlib import nullcontext
from datetime import date, timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import polars as pl
import pytest
import torch
import yaml

import scripts.train as train


@pytest.fixture
def entrypoint(tmp_path, monkeypatch):
    root = tmp_path / "project"
    (root / "configs").mkdir(parents=True)
    (root / "scripts").mkdir()
    feature_dir = root / "data" / "feature"
    feature_dir.mkdir(parents=True)
    sales = pl.DataFrame([
        {
            "store_id": store,
            "item_id": item,
            "date": date(2016, 3, 17) + timedelta(days=day),
            "units_sold": float(base + day % 3),
            "sell_price": base / 10.0,
            "wday": day % 7 + 1,
        }
        for store, item, base in [("S2", "B", 20), ("S1", "A", 10)]
        for day in range(11)
    ])
    data_path = feature_dir / "sales.parquet"
    sales.write_parquet(data_path)
    monkeypatch.setattr(train, "__file__", str(root / "scripts" / "train.py"))
    monkeypatch.setattr(train.torch.cuda, "is_available", lambda: False)

    def prepare(model_key, *, criterion="mae", logs_enable=False, multivariate=True):
        config = {
            "data": {"directory": "data", "sampling": {"seed": 9}},
            "features": {"directory": "feature", "filename": "sales.parquet"},
            "split": {
                "train_end": "2016-03-23",
                "validation_end": "2016-03-25",
                "test_end": "2016-03-27",
            },
            "train": {
                "seed": 42,
                "model": model_key,
                "criterion": criterion,
                "logs_enable": logs_enable,
            },
        }
        train_config = config["train"]
        if model_key == "arima":
            train_config["arima"] = {"horizon": 2, "order": [0, 1, 0]}
        else:
            config["features"]["warm_up"] = 0
            train_config.update({
                "lookback": 4,
                "horizon": 2,
                "train_batch_size": 2,
                "valid_batch_size": 2,
                "epochs": 1,
                "patience": 1,
                "checkpoint_interval": 1,
                "checkpoint_directory": "model_states",
            })
            if model_key == "lstm":
                train_config["lstm"] = {
                    "feature_columns": ["units_sold", "sell_price"] if multivariate else None,
                    "hidden_size": 4,
                    "num_layers": 1,
                }
            elif model_key == "tft":
                train_config["tft"] = {
                    "history_observed_features": ["units_sold", "sell_price"],
                    "known_future_features": ["wday"],
                    "static_features": ["store_id", "item_id"],
                    "hidden_size": 4,
                    "num_layers": 2,
                    "dropout": 0.25,
                    "num_heads": 2,
                }
            elif model_key == "seasonal_naive":
                train_config["season_length"] = 2
            if model_key in {"lstm", "tft"}:
                train_config["optimizer"] = {"lr": 0.003, "weight_decay": 0.02}
        if logs_enable:
            config["services"] = {
                "mlflow": {"host": "127.0.0.1", "ports": {"tracking": 5111}}
            }
        (root / "configs/default.yaml").write_text(
            yaml.safe_dump(config), encoding="utf-8"
        )
        return config

    reader = Mock(wraps=train.pl.read_parquet)
    monkeypatch.setattr(train.pl, "read_parquet", reader)
    constructors = {}
    for name in ["NaiveBaseline", "SeasonalNaiveBaseline", "LSTM", "TFT"]:
        constructors[name] = Mock(wraps=getattr(train, name))
        monkeypatch.setattr(train, name, constructors[name])
    dataset_builder = Mock(wraps=train.create_dataset)
    tft_builder = Mock(wraps=train.TFTDataset)
    loader_builder = Mock(wraps=train.create_dataloader)
    monkeypatch.setattr(train, "create_dataset", dataset_builder)
    monkeypatch.setattr(train, "TFTDataset", tft_builder)
    monkeypatch.setattr(train, "create_dataloader", loader_builder)
    arima = Mock(return_value={"mae": 0.5})
    monkeypatch.setattr(train, "run_arima", arima)
    writer = Mock(side_effect=lambda **kwargs: nullcontext(object()))
    monkeypatch.setattr(train, "SummaryWriter", writer)
    active = {"value": False}
    observed = {}

    def evaluate_entrypoint(model, device, train_loader, valid_loader, criterion, epochs, **kwargs):
        assert device.type == "cpu"
        assert epochs == 1
        if kwargs["logs_enable"]:
            assert active["value"]
        inputs, target = next(iter(valid_loader))
        model.eval()
        with torch.no_grad():
            prediction = model(inputs)
        assert prediction.shape == target.shape == (2, 2)
        assert torch.isfinite(prediction).all()
        observed.update(model=model, inputs=inputs, fit_kwargs=kwargs)
        value = criterion(prediction, target).item()
        return (0.7 if kwargs["optimizer"] is not None else None), value

    fit = Mock(side_effect=evaluate_entrypoint)
    monkeypatch.setattr(train, "fit", fit)
    logging = {}
    for name in ["set_tracking_uri", "set_experiment", "start_run", "log_params"]:
        logging[name] = Mock(side_effect=AssertionError("Unexpected MLflow call"))
        monkeypatch.setattr(train.mlflow, name, logging[name])
    return SimpleNamespace(
        root=root, sales=sales, data_path=data_path, prepare=prepare, reader=reader,
        constructors=constructors, dataset_builder=dataset_builder,
        tft_builder=tft_builder, loader_builder=loader_builder,
        arima=arima, writer=writer, fit=fit, observed=observed, active=active,
    )


@pytest.mark.parametrize("criterion_name", ["mae", "rmse", "wape"])
def test_arima_dispatch_needs_only_arima_and_common_configuration(entrypoint, criterion_name):
    logs_enable = criterion_name == "rmse"
    config = entrypoint.prepare("arima", criterion=criterion_name, logs_enable=logs_enable)

    train.main()

    entrypoint.arima.assert_called_once()
    args, kwargs = entrypoint.arima.call_args
    assert len(args) == 1
    assert args[0].equals(entrypoint.sales)
    assert kwargs == {
        "criterion": getattr(train, f"{criterion_name}_loss"),
        "train_end": date(2016, 3, 23),
        "validation_end": date(2016, 3, 25),
        "test_end": date(2016, 3, 27),
        "horizon": 2,
        "order": (0, 1, 0),
        "logs_enable": logs_enable,
        "mlflow_config": config.get("services", {}).get("mlflow"),
    }
    assert entrypoint.reader.call_args.args[0] == entrypoint.data_path
    for constructor in entrypoint.constructors.values():
        constructor.assert_not_called()
    entrypoint.dataset_builder.assert_not_called()
    entrypoint.tft_builder.assert_not_called()
    entrypoint.loader_builder.assert_not_called()
    entrypoint.fit.assert_not_called()
    entrypoint.writer.assert_not_called()


@pytest.mark.parametrize(
    "model_key, multivariate, expected_class",
    [
        ("naive", True, "NaiveBaseline"),
        ("seasonal_naive", True, "SeasonalNaiveBaseline"),
        ("lstm", False, "LSTM"),
        ("lstm", True, "LSTM"),
        ("tft", True, "TFT"),
    ],
    ids=["naive", "seasonal", "lstm_single", "lstm_features", "tft"],
)
def test_only_selected_pytorch_model_is_initialized(entrypoint, model_key, multivariate, expected_class):
    entrypoint.prepare(model_key, multivariate=multivariate)

    train.main()

    for name, constructor in entrypoint.constructors.items():
        assert constructor.call_count == (1 if name == expected_class else 0)
    entrypoint.arima.assert_not_called()
    entrypoint.fit.assert_called_once()
    assert [call.kwargs["shuffle"] for call in entrypoint.loader_builder.call_args_list] == [True, False]
    kwargs = entrypoint.observed["fit_kwargs"]
    assert kwargs["checkpoint_path"].name == "model_states"
    assert kwargs["checkpoint_path"].parent.parent == entrypoint.root / "data"
    assert kwargs["patience"] == kwargs["checkpoint_interval"] == 1
    if model_key in {"lstm", "tft"}:
        assert isinstance(kwargs["optimizer"], torch.optim.AdamW)
        assert kwargs["optimizer"].param_groups[0]["lr"] == 0.003
        assert kwargs["optimizer"].param_groups[0]["weight_decay"] == 0.02
    else:
        assert kwargs["optimizer"] is None
    if model_key == "tft":
        entrypoint.dataset_builder.assert_not_called()
        args = entrypoint.constructors["TFT"].call_args.kwargs
        assert args["num_observed_features"] == 2
        assert args["num_known_features"] == 1
        assert args["static_cardinalities"] == {"store_id": 2, "item_id": 2}
        assert args["dropout"] == 0.25
        assert args["num_heads"] == args["num_layers"] == 2
        assert entrypoint.tft_builder.call_args.kwargs["static_mappings"] == {
            "store_id": {"S1": 0, "S2": 1},
            "item_id": {"A": 0, "B": 1},
        }
    else:
        entrypoint.tft_builder.assert_not_called()
        columns = entrypoint.dataset_builder.call_args.kwargs["feature_columns"]
        assert columns == (["units_sold", "sell_price"] if model_key == "lstm" and multivariate else None)
        if model_key == "lstm":
            assert entrypoint.observed["model"].lstm.input_size == (2 if multivariate else 1)


def test_tft_logs_actual_model_parameters_inside_the_run(entrypoint, monkeypatch):
    entrypoint.prepare("tft", logs_enable=True)

    class RunContext:
        def __enter__(self):
            entrypoint.active["value"] = True

        def __exit__(self, exc_type, exc_value, traceback):
            entrypoint.active["value"] = False

    tracking = Mock()
    experiment = Mock()
    start = Mock(return_value=RunContext())

    def record_params(params):
        assert entrypoint.active["value"]
        entrypoint.observed["params"] = params.copy()

    params = Mock(side_effect=record_params)
    for name, stub in [
        ("set_tracking_uri", tracking), ("set_experiment", experiment),
        ("start_run", start), ("log_params", params),
    ]:
        monkeypatch.setattr(train.mlflow, name, stub)

    train.main()

    tracking.assert_called_once_with("http://127.0.0.1:5111")
    experiment.assert_called_once_with("retail-demand-forecasting")
    assert start.call_args.kwargs["run_name"].startswith("TFT_")
    params.assert_called_once()
    recorded = entrypoint.observed["params"]
    assert recorded["hidden_size"] == 4
    assert recorded["num_layers"] == recorded["num_heads"] == 2
    assert recorded["dropout"] == 0.25
    assert recorded["history_observed_features"] == "units_sold,sell_price"
    assert recorded["known_future_features"] == "wday"
    assert recorded["static_features"] == "store_id,item_id"
    assert recorded["input_size"] == 3
    assert recorded["lr"] == 0.003
    assert not entrypoint.active["value"]


@pytest.mark.parametrize("invalid_field, invalid_value", [("model", "unknown"), ("criterion", "mape")])
def test_unknown_model_or_criterion_fails_before_reading_data(entrypoint, invalid_field, invalid_value):
    entrypoint.prepare(
        invalid_value if invalid_field == "model" else "naive",
        criterion=invalid_value if invalid_field == "criterion" else "mae",
    )

    with pytest.raises(ValueError, match=f"Unsupported {invalid_field}"):
        train.main()

    entrypoint.reader.assert_not_called()

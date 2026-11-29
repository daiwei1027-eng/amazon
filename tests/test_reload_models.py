from datetime import date, timedelta
from math import sqrt
from types import SimpleNamespace
from unittest.mock import Mock

import polars as pl
import pytest
import torch
import yaml

from models.lstm import LSTM
import scripts.reload_LSTM as reload_lstm
import scripts.reload_naive as reload_naive
import scripts.reload_seasonal_naive as reload_seasonal_naive


@pytest.fixture
def window_project(tmp_path, monkeypatch):
    root = tmp_path / "project"
    (root / "scripts").mkdir(parents=True)
    (root / "configs").mkdir()
    feature_dir = root / "data" / "feature"
    feature_dir.mkdir(parents=True)
    sales = pl.DataFrame([
        {
            "store_id": store,
            "item_id": "ITEM_A",
            "date": date(2016, 3, 17) + timedelta(days=day),
            "units_sold": float(base + day),
            "sell_price": 2.0,
        }
        for store, base in [("S2", 20), ("S1", 10)]
        for day in range(11)
    ])
    sales.write_parquet(feature_dir / "sales.parquet")
    config = {
        "data": {"directory": "data"},
        "features": {"directory": "feature", "filename": "sales.parquet", "warm_up": 0},
        "split": {
            "train_end": "2016-03-23",
            "validation_end": "2016-03-25",
            "test_end": "2016-03-27",
        },
        "train": {
            "model": "arima",
            "logs_enable": True,
            "criterion": "rmse",
            "lookback": 4,
            "horizon": 2,
            "valid_batch_size": 2,
            "test_batch_size": 2,
        },
    }
    config_path = root / "configs/default.yaml"

    def write_config():
        config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    def make_checkpoint(feature_columns=None, num_layers=1):
        config["train"]["lstm"] = {
            "feature_columns": feature_columns,
            "hidden_size": 4,
            "num_layers": num_layers,
        }
        write_config()
        model = LSTM(
            horizon=2, hidden_size=4, num_layers=num_layers,
            input_size=len(feature_columns) if feature_columns is not None else 1,
        )
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
            model.head.bias.copy_(torch.tensor([2.0, 4.0]))
        path = root / "data/saved_lstm/checkpoints/best.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_state_dict": model.state_dict(),
            "epoch": 3,
            "valid_loss": 19.5,
            "metric_name": "MAE",
        }, path)
        return path

    write_config()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(reload_lstm, "RUN_NAME", "saved_lstm")
    for module, filename in [
        (reload_lstm, "reload_LSTM.py"),
        (reload_naive, "reload_naive.py"),
        (reload_seasonal_naive, "reload_seasonal_naive.py"),
    ]:
        monkeypatch.setattr(module, "__file__", str(root / "scripts" / filename))
    return SimpleNamespace(
        root=root, config=config, write_config=write_config,
        make_checkpoint=make_checkpoint,
    )


@pytest.mark.parametrize(
    "feature_columns, num_layers",
    [(None, 1), (["units_sold", "sell_price"], 2)],
    ids=["single_variable", "multivariate_two_layers"],
)
def test_lstm_restores_its_own_checkpoint_and_evaluates_validation(
    window_project, monkeypatch, capsys, feature_columns, num_layers
):
    checkpoint_path = window_project.make_checkpoint(feature_columns, num_layers)
    loader = Mock(wraps=torch.load)
    monkeypatch.setattr(torch, "load", loader)

    results = reload_lstm.main()

    assert results == pytest.approx({"MAE": 19.5, "RMSE": sqrt(405.5), "WAPE": 78 / 90})
    loader.assert_called_once()
    assert loader.call_args.args[0] == checkpoint_path
    assert loader.call_args.kwargs["weights_only"] is True
    assert loader.call_args.kwargs["map_location"].type == "cpu"
    output = capsys.readouterr().out
    assert "Run: saved_lstm" in output
    assert "Best epoch: 3" in output
    assert "Saved MAE: 19.5" in output


@pytest.mark.parametrize(
    "module, expected",
    [
        (reload_naive, {"MAE": 1.5, "RMSE": sqrt(2.5), "WAPE": 6 / 90}),
        (reload_seasonal_naive, {"MAE": 2.0, "RMSE": 2.0, "WAPE": 8 / 90}),
    ],
    ids=["naive", "seasonal_naive"],
)
def test_baselines_rebuild_without_checkpoints_or_other_model_configuration(
    window_project, monkeypatch, module, expected
):
    if module is reload_seasonal_naive:
        window_project.config["train"]["season_length"] = 2
        window_project.write_config()
    loader = Mock(side_effect=AssertionError("Baselines have no fitted weights to load"))
    monkeypatch.setattr(torch, "load", loader)

    results = module.main()

    assert results == pytest.approx(expected)
    loader.assert_not_called()


def test_lstm_reports_missing_checkpoint(window_project):
    with pytest.raises(FileNotFoundError):
        reload_lstm.main()


def test_lstm_rejects_feature_width_that_does_not_match_checkpoint(window_project):
    window_project.make_checkpoint(feature_columns=None)
    window_project.config["train"]["lstm"]["feature_columns"] = ["units_sold", "sell_price"]
    window_project.write_config()

    with pytest.raises(RuntimeError, match="size mismatch"):
        reload_lstm.main()

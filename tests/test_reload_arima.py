from datetime import date, timedelta
from unittest.mock import Mock
import urllib.request

import numpy as np
import polars as pl
import pytest
import yaml
from statsmodels.tsa.arima.model import ARIMA

import scripts.reload_arima as reload_arima


@pytest.fixture
def saved_run(tmp_path, monkeypatch):
    root = tmp_path / "project"
    (root / "scripts").mkdir(parents=True)
    (root / "configs").mkdir()
    feature_dir = root / "data" / "feature"
    feature_dir.mkdir(parents=True)
    model_dir = root / "data" / "saved_run" / "checkpoints"
    model_dir.mkdir(parents=True)
    train_end = date(2016, 3, 23)
    config = {
        "data": {"directory": "data"},
        "features": {"directory": "feature", "filename": "sales.parquet"},
        "split": {
            "train_end": train_end.isoformat(),
            "validation_end": (train_end + timedelta(days=30)).isoformat(),
            "test_end": (train_end + timedelta(days=60)).isoformat(),
        },
        "train": {"arima": {"horizon": 30}},
    }
    rows = []
    for store, base, slope in [("CA_1", 10, 1), ("CA_2", 100, 2)]:
        history = base + np.arange(56) % 7
        ARIMA(history, order=(0, 1, 0)).fit().save(
            str(model_dir / f"{store}__ITEM_A.pkl")
        )
        for day in range(116):
            if day < 56:
                units = int(history[day])
            elif day < 86:
                units = int(history[-1]) + slope * (day - 55)
            else:
                units = 999999
            rows.append((
                store, "ITEM_A", train_end - timedelta(days=55) + timedelta(days=day), units
            ))
    sales = pl.DataFrame(
        rows[::-1], schema=["store_id", "item_id", "date", "units_sold"], orient="row"
    )
    data_path = feature_dir / "sales.parquet"
    sales.write_parquet(data_path)
    config_path = root / "configs" / "default.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    monkeypatch.setattr(reload_arima, "__file__", str(root / "scripts/reload_arima.py"))
    monkeypatch.setattr(reload_arima, "RUN_NAME", "saved_run")
    fit = Mock(side_effect=AssertionError("Reload must not fit models"))
    network = Mock(side_effect=AssertionError("Reload must work offline"))
    monkeypatch.setattr(ARIMA, "fit", fit)
    monkeypatch.setattr(urllib.request, "urlopen", network)
    return {
        "sales": sales, "data_path": data_path, "model_dir": model_dir,
        "config": config, "config_path": config_path, "fit": fit, "network": network,
    }


def test_restores_all_models_and_computes_global_metrics_offline(saved_run, capsys):
    results = reload_arima.main()

    errors = np.concatenate([np.arange(1, 31), 2 * np.arange(1, 31)])
    labels = saved_run["sales"].filter(
        (pl.col("date") > date(2016, 3, 23))
        & (pl.col("date") <= date(2016, 4, 22))
    )["units_sold"].to_numpy()
    assert set(results) == {"MAE", "RMSE", "WAPE"}
    assert results["MAE"] == pytest.approx(23.25)
    assert results["RMSE"] == pytest.approx(np.sqrt(np.mean(errors.astype(float) ** 2)), rel=1e-6)
    assert results["WAPE"] == pytest.approx(errors.sum() / np.abs(labels).sum(), rel=1e-6)
    output = capsys.readouterr().out
    assert "Loaded models: 2" in output
    assert "MAE: 23.250000" in output
    saved_run["fit"].assert_not_called()
    saved_run["network"].assert_not_called()


def test_missing_series_model_is_reported(saved_run):
    model_path = saved_run["model_dir"] / "CA_2__ITEM_A.pkl"
    model_path.unlink()

    with pytest.raises(FileNotFoundError, match="CA_2__ITEM_A"):
        reload_arima.main()


def test_changed_training_data_is_rejected(saved_run):
    changed = saved_run["sales"].with_columns(
        pl.when(pl.col("date") <= date(2016, 3, 23))
        .then(pl.col("units_sold") + 1)
        .otherwise(pl.col("units_sold"))
        .alias("units_sold")
    )
    changed.write_parquet(saved_run["data_path"])

    with pytest.raises(ValueError, match="Saved training history differs"):
        reload_arima.main()


def test_validation_dates_must_match_horizon(saved_run):
    saved_run["config"]["train"]["arima"]["horizon"] = 29
    saved_run["config_path"].write_text(
        yaml.safe_dump(saved_run["config"]), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="Validation dates must match horizon"):
        reload_arima.main()

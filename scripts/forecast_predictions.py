import polars as pl
import torch
from torch.utils.data import DataLoader, SequentialSampler, Subset

from etc.dataset import ForecastDataset
from scripts.prediction_frame import ForecastWindow, predictions_to_frame


def collect_window_predictions(
    model: torch.nn.Module, device: torch.device, dataloader: DataLoader
) -> pl.DataFrame:
    """Forecast a time split in order and attach source-series metadata."""
    subset = dataloader.dataset
    if not isinstance(subset, Subset) or not isinstance(subset.dataset, ForecastDataset):
        raise TypeError("Prediction loader must use a time split of ForecastDataset")
    if not isinstance(dataloader.sampler, SequentialSampler) or dataloader.drop_last:
        raise ValueError("Prediction loader requires shuffle=False and drop_last=False")

    dataset = subset.dataset
    windows = []
    offset = 0
    model.to(device)
    model.eval()
    with torch.no_grad():
        for inputs, target in dataloader:
            if isinstance(inputs, dict):
                inputs = {name: tensor.to(device) for name, tensor in inputs.items()}
            else:
                inputs = inputs.to(device)
            prediction = model(inputs)
            if prediction.shape != target.shape or target.ndim != 2:
                raise ValueError("Predictions and targets must have matching batch and horizon dimensions")

            batch_end = offset + target.shape[0]
            for sample_index, actual, forecast in zip(
                subset.indices[offset:batch_end],
                target.tolist(),
                prediction.cpu().tolist(),
                strict=True,
            ):
                series_index, target_start = dataset.sample_index[sample_index]
                series = dataset.series[series_index]
                dates = series["date"]
                windows.append(ForecastWindow(
                    store_id=series["store_id"][0],
                    item_id=series["item_id"][0],
                    forecast_origin=dates[target_start - 1],
                    target_dates=dates.slice(target_start, dataset.horizon).to_list(),
                    actual=actual,
                    prediction=forecast,
                ))
            offset = batch_end

    if offset != len(subset):
        raise ValueError("Prediction loader did not return every sample in the time split")
    return predictions_to_frame(model.__class__.__name__, windows)

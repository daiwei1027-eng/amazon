from datetime import date
from etc.arima_dataset import ARIMADataset
import numpy as np
def split_arima_by_time(
    dataset: ARIMADataset,
    train_end: date,
    validation_end: date,
    test_end: date,
) -> tuple[list[dict], list[dict], list[dict]]:
    if not train_end<validation_end<test_end:
        raise ValueError("Train_end<Validation_end<Test_end")
    if len(dataset) == 0:
        raise ValueError("Dataset must contain at least one series")
    train_parts = []
    validation_parts = []
    test_parts = []

    for sample in dataset:
        dates = sample["date"]
        units_sold = sample["units_sold"]

        train_mask = dates <= np.datetime64(train_end)
        validation_mask = (
                (dates > np.datetime64(train_end))
                & (dates <= np.datetime64(validation_end))
        )
        test_mask = (
                (dates > np.datetime64(validation_end))
                & (dates <= np.datetime64(test_end))
        )

        for parts, mask in (
                (train_parts, train_mask),
                (validation_parts, validation_mask),
                (test_parts, test_mask),
        ):
            parts.append({
                "date": dates[mask],
                "units_sold": units_sold[mask],
            })

    return train_parts, validation_parts, test_parts

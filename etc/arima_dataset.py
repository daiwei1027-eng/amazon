import numpy as np
import polars as pl
from torch.utils.data import Dataset

class ARIMADataset(Dataset):
    def __init__(self, sales: pl.DataFrame):
        self.series: list[pl.DataFrame] = []
        required_columns = {
            "store_id",
            "item_id",
            "date",
            "units_sold",
        }
        missing_columns = required_columns - set(sales.columns)

        if missing_columns:
            raise ValueError(
                f"Missing required columns: {sorted(missing_columns)}"
            )
        self.series = (
            sales
            .sort(["store_id", "item_id", "date"])
            .partition_by(
                ["store_id", "item_id"],
                maintain_order=True,
            )
        )

    def __len__(self) -> int:
        return len(self.series)

    def __getitem__(self, index: int) -> dict[str, str | np.ndarray]:
        if not 0 <= index < len(self.series):
            raise IndexError(index)
        series = self.series[index]
        return {
            "date": series["date"].to_numpy(),
            "units_sold": series["units_sold"].to_numpy(),
        }

from datetime import date

import numpy as np
import polars as pl
import pytest

from etc.arima_dataset import ARIMADataset


@pytest.fixture
def sales():
    return pl.DataFrame(
        [
            ("STORE_2", "A", date(2016, 3, 22), 31),
            ("STORE_1", "B", date(2016, 3, 22), 22),
            ("STORE_1", "A", date(2016, 3, 23), 13),
            ("STORE_1", "A", date(2016, 3, 21), 0),
            ("STORE_1", "B", date(2016, 3, 21), 21),
            ("STORE_1", "A", date(2016, 3, 22), 12),
        ],
        schema=["store_id", "item_id", "date", "units_sold"],
        orient="row",
    ).with_columns(pl.lit(None, dtype=pl.Float64).alias("sell_price"))


def test_groups_and_sorts_series_without_mixing_stores_or_items(sales):
    original = sales.clone()
    dataset = ARIMADataset(sales)
    expected = [
        ([date(2016, 3, 21), date(2016, 3, 22), date(2016, 3, 23)], [0, 12, 13]),
        ([date(2016, 3, 21), date(2016, 3, 22)], [21, 22]),
        ([date(2016, 3, 22)], [31]),
    ]

    assert len(dataset) == 3
    for sample, (dates, units_sold) in zip(dataset, expected, strict=True):
        assert set(sample) == {"date", "units_sold"}
        assert isinstance(sample["date"], np.ndarray)
        assert isinstance(sample["units_sold"], np.ndarray)
        assert sample["date"].shape == sample["units_sold"].shape == (len(dates),)
        assert np.issubdtype(sample["date"].dtype, np.datetime64)
        assert np.issubdtype(sample["units_sold"].dtype, np.number)
        np.testing.assert_array_equal(
            sample["date"], np.array(dates, dtype="datetime64[D]")
        )
        np.testing.assert_array_equal(sample["units_sold"], units_sold)

    assert sales.equals(original)


@pytest.mark.parametrize("column", ["store_id", "item_id", "date", "units_sold"])
def test_missing_required_column_is_reported(sales, column):
    with pytest.raises(ValueError, match=column):
        ARIMADataset(sales.drop(column))


@pytest.mark.parametrize("index", [-1, 3])
def test_out_of_range_index_is_rejected(sales, index):
    dataset = ARIMADataset(sales)

    with pytest.raises(IndexError):
        dataset[index]


def test_empty_table_with_required_columns_has_no_series(sales):
    dataset = ARIMADataset(sales.head(0))

    assert len(dataset) == 0
    with pytest.raises(IndexError):
        dataset[0]

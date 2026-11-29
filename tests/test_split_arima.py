from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest
from torch.utils.data import Dataset

from etc.arima_dataset import ARIMADataset
from scripts.split_arima import split_arima_by_time


TRAIN_END = date(2016, 3, 23)
VALIDATION_END = date(2016, 3, 25)
TEST_END = date(2016, 3, 27)


@pytest.fixture
def sales():
    rows = [
        (store, item, date(2016, 3, 21) + timedelta(days=day), base + day)
        for store, item, base in [
            ("STORE_2", "A", 300),
            ("STORE_1", "B", 200),
            ("STORE_1", "A", 100),
        ]
        for day in range(9)
    ]
    return pl.DataFrame(
        rows[::-1],
        schema=["store_id", "item_id", "date", "units_sold"],
        orient="row",
    )


def assert_sample(sample, dates, units_sold):
    assert set(sample) == {"date", "units_sold"}
    assert isinstance(sample["date"], np.ndarray)
    assert isinstance(sample["units_sold"], np.ndarray)
    assert sample["date"].shape == sample["units_sold"].shape == (len(dates),)
    np.testing.assert_array_equal(
        sample["date"], np.array(dates, dtype="datetime64[D]")
    )
    np.testing.assert_array_equal(sample["units_sold"], units_sold)


def test_boundaries_keep_dates_values_and_series_aligned(sales):
    dataset = ARIMADataset(sales)
    original = [
        {name: values.copy() for name, values in sample.items()}
        for sample in dataset
    ]

    splits = split_arima_by_time(dataset, TRAIN_END, VALIDATION_END, TEST_END)

    assert isinstance(splits, tuple)
    assert len(splits) == 3
    expected_days = [
        [date(2016, 3, 21), date(2016, 3, 22), TRAIN_END],
        [date(2016, 3, 24), VALIDATION_END],
        [date(2016, 3, 26), TEST_END],
    ]
    expected_offsets = [[0, 1, 2], [3, 4], [5, 6]]
    for part, dates, offsets in zip(splits, expected_days, expected_offsets, strict=True):
        assert isinstance(part, list)
        assert len(part) == 3
        for sample, base in zip(part, [100, 200, 300], strict=True):
            assert_sample(sample, dates, [base + offset for offset in offsets])

    for sample, before in zip(dataset, original, strict=True):
        assert_sample(sample, before["date"], before["units_sold"])
    assert sales.height == 27


@pytest.mark.parametrize(
    "cutoff, unchanged_parts",
    [(TRAIN_END, 1), (VALIDATION_END, 2)],
    ids=["validation_and_test_values", "test_values"],
)
def test_future_sales_changes_do_not_affect_earlier_periods(sales, cutoff, unchanged_parts):
    changed = sales.with_columns(
        pl.when(pl.col("date") > cutoff)
        .then(pl.col("units_sold") + 10000)
        .otherwise(pl.col("units_sold"))
        .alias("units_sold")
    )
    before = split_arima_by_time(
        ARIMADataset(sales), TRAIN_END, VALIDATION_END, TEST_END
    )
    after = split_arima_by_time(
        ARIMADataset(changed), TRAIN_END, VALIDATION_END, TEST_END
    )

    for part_before, part_after in zip(
        before[:unchanged_parts], after[:unchanged_parts], strict=True
    ):
        for sample_before, sample_after in zip(part_before, part_after, strict=True):
            assert_sample(
                sample_after, sample_before["date"], sample_before["units_sold"]
            )
    assert not np.array_equal(
        before[unchanged_parts][0]["units_sold"],
        after[unchanged_parts][0]["units_sold"],
    )


def test_empty_periods_preserve_each_series_position():
    rows = [
        ("STORE_1", "A", date(2016, 3, 21) + timedelta(days=i), 100 + i)
        for i in range(7)
    ] + [
        ("STORE_1", "B", date(2016, 3, 21), 200),
        ("STORE_1", "B", date(2016, 3, 22), 201),
        ("STORE_1", "C", date(2016, 3, 26), 300),
        ("STORE_1", "C", TEST_END, 301),
    ]
    dataset = ARIMADataset(pl.DataFrame(
        rows[::-1],
        schema=["store_id", "item_id", "date", "units_sold"],
        orient="row",
    ))

    train, valid, test = split_arima_by_time(
        dataset, TRAIN_END, VALIDATION_END, TEST_END
    )

    assert [len(train), len(valid), len(test)] == [3, 3, 3]
    assert [[len(sample["date"]) for sample in part] for part in (train, valid, test)] == [
        [3, 2, 0], [2, 0, 0], [2, 0, 2]
    ]
    assert_sample(train[1], [date(2016, 3, 21), date(2016, 3, 22)], [200, 201])
    assert_sample(test[2], [date(2016, 3, 26), TEST_END], [300, 301])
    for part, indices in ((train, [2]), (valid, [1, 2]), (test, [1])):
        for index in indices:
            assert_sample(part[index], [], [])


@pytest.mark.parametrize(
    "boundaries",
    [
        (TRAIN_END, TRAIN_END, TEST_END),
        (TRAIN_END, VALIDATION_END, VALIDATION_END),
        (VALIDATION_END, TRAIN_END, TEST_END),
        (TRAIN_END, TEST_END, VALIDATION_END),
    ],
    ids=["equal_train_valid", "equal_valid_test", "reversed_train_valid", "reversed_valid_test"],
)
def test_non_increasing_boundaries_are_rejected(sales, boundaries):
    with pytest.raises(ValueError):
        split_arima_by_time(ARIMADataset(sales), *boundaries)


def test_empty_dataset_is_rejected(sales):
    with pytest.raises(ValueError, match="series"):
        split_arima_by_time(
            ARIMADataset(sales.head(0)), TRAIN_END, VALIDATION_END, TEST_END
        )


def test_split_uses_public_numpy_samples_without_dataframe_storage():
    class ArrayOnlyDataset(Dataset):
        def __init__(self):
            self.samples = [{
                "date": np.array([TRAIN_END, VALIDATION_END, TEST_END], dtype="datetime64[D]"),
                "units_sold": np.array([10.0, 20.0, 30.0]),
            }]

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, index):
            return self.samples[index]

    splits = split_arima_by_time(
        ArrayOnlyDataset(), TRAIN_END, VALIDATION_END, TEST_END
    )

    for part, day, units in zip(
        splits, [TRAIN_END, VALIDATION_END, TEST_END], [10.0, 20.0, 30.0], strict=True
    ):
        assert len(part) == 1
        assert_sample(part[0], [day], [units])

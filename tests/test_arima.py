import numpy as np
import pytest

from models.arima import ARIMABaseline


@pytest.fixture
def history():
    rng = np.random.default_rng(42)
    innovations = rng.normal(scale=0.3, size=160)
    changes = np.zeros(160)
    for t in range(1, len(changes)):
        changes[t] = (
            0.6 * changes[t - 1]
            + innovations[t]
            + 0.2 * innovations[t - 1]
        )
    return 100.0 + np.cumsum(changes[-56:])


@pytest.mark.parametrize("horizon", [0, -1])
def test_non_positive_horizon_is_rejected(horizon):
    with pytest.raises(ValueError, match="horizon"):
        ARIMABaseline(horizon=horizon)


def test_predict_requires_fit():
    model = ARIMABaseline(horizon=30)

    with pytest.raises(RuntimeError, match="fit"):
        model.predict()


@pytest.mark.parametrize("horizon", [1, 30])
def test_random_walk_forecasts_last_observation(history, horizon):
    # Without drift, ARIMA(0, 1, 0) has a constant point forecast.
    model = ARIMABaseline(horizon=horizon, order=(0, 1, 0))
    model.fit(history)

    prediction = np.asarray(model.predict())

    assert prediction.shape == (horizon,)
    assert np.isfinite(prediction).all()
    np.testing.assert_allclose(
        prediction,
        np.full(horizon, history[-1]),
        rtol=1e-7,
        atol=1e-6,
    )


def test_default_order_fits_and_predicts_without_changing_history(history):
    original_history = history.copy()
    model = ARIMABaseline(horizon=30)

    model.fit(history)
    prediction = np.asarray(model.predict())

    assert prediction.shape == (30,)
    assert np.isfinite(prediction).all()
    np.testing.assert_array_equal(history, original_history)
    np.testing.assert_array_equal(np.asarray(model.predict()), prediction)


def test_refit_updates_only_the_fitted_instance(history):
    first = ARIMABaseline(horizon=3, order=(0, 1, 0))
    second = ARIMABaseline(horizon=3, order=(0, 1, 0))
    first.fit(history)
    second.fit(history + 100.0)

    first.fit(history - 20.0)

    np.testing.assert_allclose(
        np.asarray(first.predict()),
        np.full(3, history[-1] - 20.0),
        rtol=1e-7,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray(second.predict()),
        np.full(3, history[-1] + 100.0),
        rtol=1e-7,
        atol=1e-6,
    )

from statsmodels.tsa.arima.model import ARIMA

class ARIMABaseline:
    def __init__(
        self,
        horizon: int,
        order: tuple[int, int, int] = (1, 1, 1),
    ):
        if horizon <= 0:
            raise ValueError("horizon must be positive")

        self.horizon = horizon
        self.order = order
        self.fitted_result = None

    def fit(self, history):
        model =ARIMA(history, order=self.order)
        fitted = model.fit()
        self.fitted_result = fitted

    def predict(self):
        if self.fitted_result is None:
            raise RuntimeError("Call fit() before predict()")
        return self.fitted_result.forecast(steps=self.horizon)
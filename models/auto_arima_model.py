import pandas as pd
from pmdarima import auto_arima

class AutoARIMA_Model:

    def __init__(self, data, column='Close'):
        self.data = data
        self.column = column
        self.model = None

    def fit_model(self, seasonal=False, m=1, max_order=5, suppress_warnings=True, stepwise=True,
                  information_criterion='aic'):
        if self.data is None or self.data.empty:
            raise ValueError("Input data is empty or None.")
        if self.column not in self.data.columns:
            raise ValueError(f"'{self.column}' column not found in data.")

        # Convert to numeric and interpolate
        series = pd.to_numeric(self.data[self.column], errors='coerce')
        series = series.interpolate(method='time', limit_direction='both').dropna()

        # ✅ Bonus: Check for empty series after cleaning
        if series.empty:
            raise ValueError(f"[AutoARIMA] '{self.column}' series is empty after cleaning.")
        if series.isnull().any():
            raise ValueError(f"'{self.column}' contains NaN values after interpolation.")

        if len(series) < (max_order * 5):
            raise ValueError("Not enough data points for Auto ARIMA fitting.")

        # Dynamic parameter tuning for large datasets
        if len(series) > 5000:
            seasonal, max_order, m = False, 2, 1
        elif len(series) > 2000:
            seasonal, max_order, m = False, 3, 1

        try:
            self.model = auto_arima(
                series,
                start_p=0, max_p=3,
                start_q=0, max_q=3,
                d=None,
                seasonal=seasonal,
                m=m,
                max_order=max_order,
                stepwise=stepwise,
                information_criterion=information_criterion,
                suppress_warnings=suppress_warnings,
                error_action='ignore',
                trace=False
            )
        except Exception as e:
            raise RuntimeError(f"AutoARIMA fitting failed: {e}")

    def forecast(self, steps=30):
        if self.model is None:
            raise ValueError("Model is not fitted yet. Call fit_model() first.")
        return self.model.predict(n_periods=steps)

    def fit_forecast(self, steps=30):
        self.fit_model()
        return self.forecast(steps=steps)

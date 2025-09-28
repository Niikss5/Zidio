import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

class ARIMA_Model:

    def __init__(self, data, column='Close'):
        self.data = data
        self.column = column

    def fit_forecast(self, order=(2, 1, 2), steps=30):

        if self.column not in self.data.columns:
            raise ValueError(f"Column '{self.column}' not found in data.")
        series = self.data[self.column].dropna()

        if len(series) < (order[0] + order[2] + 10):
            raise ValueError(f"Not enough data points for ARIMA fitting with order {order}.")

        try:
            model = ARIMA(series, order=order)
            model_fit = model.fit()
            forecast = model_fit.forecast(steps=steps)
            return forecast
        except Exception as e:
            print(f"ARIMA Fitting Error: {e}")
            return pd.Series([series.iloc[-1]] * steps)  # Return last value to avoid flatline crash

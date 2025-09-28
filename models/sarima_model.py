from statsmodels.tsa.statespace.sarimax import SARIMAX

class SARIMA_Model:

    def __init__(self, data, column='Close'):
        self.data = data
        self.column = column

    def fit_forecast(self, order=(1, 1, 1), seasonal_order=(1, 1, 1, 12), steps=30):
        if self.column not in self.data.columns:
            raise ValueError(f"Column '{self.column}' not found in data.")
        series = self.data[self.column].dropna()

        if len(series) < (order[0] + seasonal_order[0] + 5):
            raise ValueError(f"Not enough data points for SARIMA fitting with order {order} and seasonal_order {seasonal_order}.")

        model = SARIMAX(series, order=order, seasonal_order=seasonal_order,
                        enforce_stationarity=False, enforce_invertibility=False)
        model_fit = model.fit(disp=False)
        forecast = model_fit.forecast(steps=steps)
        return forecast

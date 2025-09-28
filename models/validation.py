import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

def train_test_split_time_series(series, test_size):
    train = series[:-test_size]
    test = series[-test_size:]
    return train, test

def validate_arima(series, order=(5,1,0), test_size=30):
    train, test = train_test_split_time_series(series, test_size)
    history = list(train)
    predictions = []

    for t in range(len(test)):
        model = ARIMA(history, order=order)
        model_fit = model.fit()
        forecast = model_fit.forecast()[0]
        predictions.append(forecast)
        history.append(test.iloc[t])

    return test, predictions

import pandas as pd
from statsmodels.tsa.stattools import adfuller

class Preprocessor:
    def __init__(self, data):
        self.data = data.copy()

    def handle_missing(self):
        # Fill NaN values with the mean of each column
        for column in self.data.columns:
            if self.data[column].isnull().any():
                mean_value = self.data[column].mean()
                self.data[column].fillna(mean_value, inplace=True)
                print(f"[INFO] Filled NaN values in '{column}' with mean: {mean_value}")

        # Additional handling: Interpolation, Backward Fill, and Forward Fill
        self.data.interpolate(method='time', inplace=True)
        self.data.fillna(method='bfill', inplace=True)
        self.data.fillna(method='ffill', inplace=True)
        self.data.dropna(how='all', inplace=True)

    def check_stationarity(self, column='Close'):
        if column not in self.data.columns:
            print(f"[WARNING] Column '{column}' is missing in data.")
            return

        if self.data[[column]].isnull().all().item():
            print(f"[WARNING] Column '{column}' is completely null.")
            return

        series = self.data[column].dropna()

        try:
            result = adfuller(series)
            if result[1] > 0.05:
                diff_col = column + '_diff'
                if diff_col not in self.data.columns:
                    self.data[diff_col] = self.data[column].diff()
                    print(f"[INFO] '{column}' was non-stationary. Differenced '{diff_col}' added.")
            else:
                print(f"[INFO] '{column}' is already stationary (p={result[1]:.4f}). No differencing applied.")
        except Exception as e:
            print(f"[ERROR] ADFuller failed on column '{column}': {e}")

    def get_differenced_series(self, column='Close'):
        if column not in self.data.columns:
            raise ValueError(f"Column '{column}' not found in data.")

        series = pd.to_numeric(self.data[column], errors='coerce').dropna()
        differenced_series = series.diff().dropna()

        if differenced_series.empty:
            raise ValueError(f"Differenced series for '{column}' is empty after differencing.")

        return differenced_series

    def add_indicators(self):
        if 'Close' in self.data.columns:
            self.data['MA_7'] = self.data['Close'].rolling(window=7).mean()
            self.data['MA_21'] = self.data['Close'].rolling(window=21).mean()
        else:
            print("[WARNING] 'Close' column missing. Moving Averages not added.")

    def get_data(self):
        return self.data

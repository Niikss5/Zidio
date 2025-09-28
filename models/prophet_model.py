from prophet import Prophet
import pandas as pd

class Prophet_Model:
    def __init__(self, data, column='Close'):
        self.data = data.reset_index()
        self.column = column

    def clean_data_for_prophet(self, df):
        if not isinstance(df, pd.DataFrame):
            raise TypeError("Prophet input must be a pandas DataFrame.")

        df = df.copy()

        print("Initial DataFrame:", df.head())
        print("Columns before renaming:", df.columns.tolist())

        if 'Date' in df.columns:
            df.rename(columns={'Date': 'ds'}, inplace=True)
        elif 'ds' not in df.columns:
            if len(df.columns) > 0:
                df.rename(columns={df.columns[0]: 'ds'}, inplace=True)
            else:
                raise ValueError("No columns found to rename for 'ds'.")

        if self.column in df.columns:
            df.rename(columns={self.column: 'y'}, inplace=True)
        elif 'y' not in df.columns and len(df.columns) > 1:
            df.rename(columns={df.columns[1]: 'y'}, inplace=True)

        df['ds'] = pd.to_datetime(df['ds'], errors='coerce')
        df['y'] = pd.to_numeric(df['y'], errors='coerce').astype(float)

        df.dropna(subset=['ds', 'y'], inplace=True)

        print("Cleaned DataFrame:", df.head())
        print("Data types after cleaning:", df.dtypes)
        print("NaN values in cleaned DataFrame:", df.isna().sum())

        if df.empty:
            raise ValueError("Cleaned DataFrame is empty after processing. Cannot proceed.")

        return df[['ds', 'y']]

    def fit_forecast_with_periods(self, periods=30, custom_df=None):
        try:
            df = self.clean_data_for_prophet(custom_df) if custom_df is not None else self.clean_data_for_prophet(
                self.data)

            print("DataFrame for Prophet:", df.head())

            model = Prophet(yearly_seasonality=True, weekly_seasonality=True)
            model.fit(df)
            future = model.make_future_dataframe(periods=periods)
            forecast = model.predict(future)
            forecast['yhat'] = forecast['yhat'].clip(lower=0)
            return forecast['yhat'].tail(periods).values
        except Exception as e:
            raise RuntimeError(f"Prophet fit_forecast failed: {e}")

    def fit_forecast(self, steps=30):
        return self.fit_forecast_with_periods(periods=steps)

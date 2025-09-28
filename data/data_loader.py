import pandas as pd
import yfinance as yf
from utils.data_utils import standardize_data

def load_csv_data(file_path):
    try:
        df = pd.read_csv(file_path, parse_dates=['Date'], index_col='Date')
        df = standardize_data(df)
        return df
    except Exception as e:
        print(f"Error loading CSV: {e}")
        return None

def fetch_stock_data(ticker, start_date, end_date, min_rows=1):
    try:
        if pd.to_datetime(start_date) >= pd.to_datetime(end_date):
            raise ValueError(f"Invalid date range: start_date {start_date} >= end_date {end_date}")

        df = yf.download(ticker, start=start_date, end=end_date, progress=False)

        if df.empty:
            raise ValueError(f"No data returned for '{ticker}'.")

        df.index.name = 'Date'
        df.sort_index(inplace=True)

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        df = standardize_data(df)

        if df[['Open', 'High', 'Low', 'Close']].isnull().all().all():
            raise ValueError(f"Fetched data for '{ticker}' has empty OHLC columns.")

        if len(df) < min_rows:
            print(f"[WARNING] Only {len(df)} rows fetched for '{ticker}'.")

        return df

    except Exception as e:
        print(f"[ERROR] Failed to fetch data for '{ticker}': {e}")
        return pd.DataFrame(columns=['Open', 'High', 'Low', 'Close', 'Volume'])

def load_uploaded_data(uploaded_file):
    try:
        df = pd.read_csv(uploaded_file, parse_dates=['Date'], index_col='Date')
        df = standardize_data(df)
        return df
    except Exception as e:
        print(f"Error loading uploaded CSV: {e}")
        return None

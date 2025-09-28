import pandas as pd

def standardize_data(df):

    df = df.copy()

    if 'Adj Close' in df.columns:
        df.drop(columns=['Adj Close'], inplace=True)

    expected_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
    for col in expected_cols:
        if col not in df.columns:
            df[col] = pd.NA

    df = df[expected_cols]
    df.sort_index(inplace=True)

    return df

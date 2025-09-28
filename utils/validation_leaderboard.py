import pandas as pd
import numpy as np
from utils.metrics import evaluate
import streamlit as st

def run_validation_loop(model_classes, data, steps=7, window_size=90, column='Close'):
    results = []
    error_log = []
    total_models = len(model_classes)
    model_idx = 0

    # Check for NaN values in the entire dataset before validation
    if data[column].isnull().any():
        st.warning(f"Input data contains NaN values in the '{column}' column before validation.")
        return None

    for name, model_class in model_classes.items():
        actual = []
        predicted = []
        model_idx += 1
        skipped_count = 0

        st.info(f"Validating {name} ({model_idx}/{total_models})...")

        total_loops = len(data) - window_size - steps
        if total_loops <= 0:
            st.warning(f"Not enough data for {name} with given window size.")
            continue

        progress_bar = st.progress(0)

        for i, start in enumerate(range(len(data) - window_size - steps, len(data) - steps)):
            train_data = data.iloc[start:start + window_size].copy()

            # Ensure datetime index for interpolation
            if not isinstance(train_data.index, pd.DatetimeIndex):
                train_data.index = pd.to_datetime(train_data.index, errors='coerce')

            train_data[column] = pd.to_numeric(train_data[column], errors='coerce')

            # Interpolate and drop rows with NaN after interpolation
            train_data = train_data.interpolate(method='time', limit_direction='both')
            train_data = train_data.dropna(subset=[column])

            # Skip if bad data
            if train_data[column].isnull().any() or np.isinf(train_data[column]).any():
                skipped_count += 1
                continue

            # Ensure enough clean data
            if len(train_data[column]) < steps:
                skipped_count += 1
                continue

            try:
                model = model_class(train_data)
                forecast = model.fit_forecast(steps=steps)

                if np.isnan(forecast).any():
                    skipped_count += 1
                    continue

                if not hasattr(forecast, '__iter__'):
                    raise TypeError(f"[{name}] Forecast output is not iterable.")

                actual_values = data[column].iloc[start + window_size:start + window_size + steps]

                if len(actual_values) == len(forecast):
                    actual.extend(actual_values)
                    predicted.extend(forecast)

            except Exception as e:
                error_log.append({
                    'Model': name,
                    'Iteration': i,
                    'StartIndex': start,
                    'WindowSize': window_size,
                    'Steps': steps,
                    'Error': str(e)
                })
                skipped_count += 1
                continue

            if i % 5 == 0:
                progress_bar.progress(min(i / total_loops, 1.0))

        progress_bar.empty()

        if actual and predicted:
            metrics = evaluate(pd.Series(actual).values, pd.Series(predicted).values)
            st.success(f"[{name}] Successful Forecasts: {len(predicted) // steps} | Skipped: {skipped_count}")
            results.append({'Model': name, 'RMSE': metrics['RMSE'], 'MAE': metrics['MAE'], 'MAPE': metrics['MAPE']})
        else:
            st.warning(f"[{name}] No valid forecasts collected. Skipped: {skipped_count}")

    # Create leaderboard
    leaderboard_df = pd.DataFrame(results).sort_values(by='RMSE').reset_index(drop=True)

    # Show error download button
    if error_log:
        error_df = pd.DataFrame(error_log)
        st.download_button("📥 Download Validation Error Log", data=error_df.to_csv(index=False),
                           file_name="validation_errors_log.csv", mime="text/csv")

    return leaderboard_df

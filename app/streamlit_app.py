import streamlit as st
from data.data_loader import fetch_stock_data, load_csv_data, load_uploaded_data
from data.preprocessor import Preprocessor
from models.arima_model import ARIMA_Model
from models.sarima_model import SARIMA_Model
from models.auto_arima_model import AutoARIMA_Model
from models.prophet_model import Prophet_Model
from models.lstm_model import LSTM_Model
from utils.visualizations import (
    plot_candlestick, plot_evaluation, plot_acf_pacf,
    plot_actual_vs_predicted, plot_interactive_time_series,
    plot_model_performance, plot_feature_importance,
    plot_forecast_uncertainty, plot_seasonality_trend_decomposition,
    plot_correlation_heatmap
)
from utils.data_health import data_health_check
from utils.metrics import evaluate
from utils.validation_leaderboard import run_validation_loop
import pandas as pd
from datetime import date
import numpy as np
from statsmodels.tsa.seasonal import seasonal_decompose
import plotly.graph_objects as go

def align_forecast_actual(actual_series, forecast_series):
    actual_series = pd.Series(actual_series)
    forecast_series = pd.Series(forecast_series)
    if isinstance(actual_series.index, pd.DatetimeIndex) and isinstance(forecast_series.index, pd.DatetimeIndex):
        common_idx = actual_series.index.intersection(forecast_series.index)
        if not common_idx.empty:
            return actual_series.loc[common_idx], forecast_series.loc[common_idx]
    actual_series = actual_series.reset_index(drop=True)
    forecast_series = forecast_series.reset_index(drop=True)
    if len(forecast_series) > len(actual_series):
        padded_actual = pd.concat([actual_series, pd.Series([np.nan] * (len(forecast_series) - len(actual_series)))], ignore_index=True)
        return padded_actual, forecast_series
    else:
        min_len = min(len(actual_series), len(forecast_series))
        return actual_series.iloc[-min_len:], forecast_series.iloc[-min_len:]

def rolling_forecast_evaluation(model_class, data, steps, window_size=180):
    actual = []
    predicted = []
    for start in range(len(data) - window_size - steps, len(data) - steps):
        train_data = data.iloc[start:start + window_size]
        model = model_class(train_data)
        try:
            forecast = model.fit_forecast(steps=steps)
            actual_val = data['Close'].iloc[start + window_size:start + window_size + steps]
            if len(actual_val) == len(forecast):
                actual.extend(actual_val)
                predicted.extend(forecast)
        except Exception:
            continue
    return pd.Series(actual), pd.Series(predicted)

def show_missing_days(data):
    try:
        missing_dates = pd.date_range(start=data.index.min(), end=data.index.max(), freq='B').difference(data.index)
        st.warning(f"Missing Trading Days: {len(missing_dates)} (from {data.index.min().date()} to {data.index.max().date()})")
    except Exception:
        st.warning("Unable to calculate missing trading days (Check Date index)")

def run_app():
    st.set_page_config(page_title="Stock Market Forecasting System", layout="wide")
    st.title("📈 Stock Market Forecasting System")

    if 'data' not in st.session_state:
        st.session_state['data'] = None

    st.sidebar.header("Data Source Selection")
    data_source = st.sidebar.selectbox("Select Data Source:", ("Fetch Live Data", "Load from Local CSV", "Upload CSV"))
    today = date.today()

    # Data fetching/loading
    if data_source == "Fetch Live Data":
        ticker = st.sidebar.text_input("Ticker", "MRF")
        start_date = st.sidebar.date_input("Start Date", pd.to_datetime("2010-01-01"))
        end_date = st.sidebar.date_input("End Date", today)
        if st.sidebar.button("Fetch Data"):
            try:
                data = fetch_stock_data(ticker, start_date, end_date)
                if data is not None and not data.empty:
                    st.session_state['data'] = data
                    st.toast(f"✅ Fetched {len(data)} rows for {ticker}")
                    st.dataframe(data)
                    show_missing_days(data)
                else:
                    st.warning("⚠️ No data fetched.")
            except Exception as e:
                st.error(f"Error fetching data: {e}")

    elif data_source == "Load from Local CSV":
        csv_file = st.sidebar.text_input("Enter CSV File Path", "data/your_stock_data.csv")
        if st.sidebar.button("Load Data"):
            try:
                data = load_csv_data(csv_file)
                if data is not None and not data.empty:
                    st.session_state['data'] = data
                    st.toast(f"✅ Loaded {len(data)} rows.")
                    st.dataframe(data)
                    show_missing_days(data)
                else:
                    st.warning("⚠️ No data loaded.")
            except Exception as e:
                st.error(f"Error loading CSV: {e}")

    elif data_source == "Upload CSV":
        uploaded_file = st.sidebar.file_uploader("Upload your CSV file", type=['csv'])
        if uploaded_file is not None:
            try:
                data = load_uploaded_data(uploaded_file)
                if data is not None and not data.empty:
                    st.session_state['data'] = data
                    st.toast(f"✅ File uploaded successfully with {len(data)} rows.")
                    st.dataframe(data)
                    show_missing_days(data)
                else:
                    st.warning("⚠️ Uploaded file is empty or invalid.")
            except Exception as e:
                st.error(f"Failed to read uploaded CSV: {e}")

    if st.sidebar.button("Reset Data"):
        st.session_state['data'] = None

    if st.session_state['data'] is not None:
        data = st.session_state['data']
        if data.empty or 'Close' not in data.columns or data['Close'].isna().all():
            st.error("❗ The 'Close' column is missing or contains only null values.")
            st.stop()

        with st.expander("🔍 Data Health Check"):
            st.json(data_health_check(data))

        with st.spinner("⚙️ Running Preprocessing..."):
            processor = Preprocessor(data)
            processor.check_stationarity()
            processor.handle_missing()
            processor.add_indicators()
            processed_data = processor.get_data()

        if processed_data.empty or 'Close' not in processed_data.columns or processed_data['Close'].isna().all():
            st.error("❗ 'Close' column missing or completely null after preprocessing.")
            st.stop()

        st.success("✅ Preprocessing Completed.")
        st.plotly_chart(plot_candlestick(processed_data), use_container_width=True)

        metrics_list = []

        st.plotly_chart(plot_interactive_time_series(processed_data), use_container_width=True)

        # ACF/PACF Toggle Section
        with st.expander("🔬 ACF & PACF Analysis"):
            acf_option = st.radio("Select Data for ACF/PACF Plot:", ("Raw Series", "Differenced Series"))
            preprocessor_for_acf = Preprocessor(processed_data)

            try:
                if acf_option == "Raw Series":
                    st.write("Showing ACF/PACF of Raw Data")
                    plot_acf_pacf(processed_data['Close'])
                else:
                    st.write("Showing ACF/PACF of Differenced (Stationary) Data")
                    differenced_series = preprocessor_for_acf.get_differenced_series('Close')
                    plot_acf_pacf(differenced_series)
            except Exception as e:
                st.error(f"Could not plot ACF/PACF: {e}")

        model_choice = st.sidebar.selectbox("Select Forecasting Model", ["ARIMA", "SARIMA", "AutoARIMA", "Prophet", "LSTM"])
        validate_model = st.sidebar.checkbox("Enable Validation (Backtesting)", value=False)

        data_size = len(processed_data)
        max_forecast = 180 if data_size >= 5000 else 90 if data_size >= 1000 else 30
        forecast_days = st.sidebar.slider("Forecast Days (Max: {})".format(max_forecast), 7, max_forecast, min(30, max_forecast))

        if st.sidebar.button("Run Forecast"):
            try:
                actual_series = processed_data['Close'].dropna()

                def add_metrics(name, actual, predicted):
                    valid = ~(pd.isna(actual) | pd.isna(predicted))
                    if valid.any():
                        metrics = evaluate(actual[valid].values, predicted[valid].values)
                        st.json(metrics)
                        metrics_list.append({'Model': name, **metrics})
                    else:
                        st.warning(f"No valid values to calculate metrics for {name}.")

                if model_choice == "ARIMA":
                    with st.spinner("Running ARIMA Model..."):
                        if validate_model:
                            actual_val, forecast_val = rolling_forecast_evaluation(ARIMA_Model, processed_data,
                                                                                   steps=forecast_days)
                        else:
                            model = ARIMA_Model(processed_data)
                            forecast_val = model.fit_forecast(steps=forecast_days)
                            actual_val, forecast_val = align_forecast_actual(actual_series, forecast_val)

                        plot_actual_vs_predicted(actual_val, forecast_val, title='ARIMA - Actual vs Predicted')
                        add_metrics("ARIMA", actual_val, forecast_val)

                elif model_choice == "SARIMA":
                    with st.spinner("Running SARIMA Model..."):
                        if validate_model:
                            actual_val, forecast_val = rolling_forecast_evaluation(SARIMA_Model, processed_data,
                                                                                   steps=forecast_days)
                        else:
                            model = SARIMA_Model(processed_data)
                            forecast_val = model.fit_forecast(steps=forecast_days)
                            actual_val, forecast_val = align_forecast_actual(actual_series, forecast_val)

                        plot_actual_vs_predicted(actual_val, forecast_val, title='SARIMA - Actual vs Predicted')
                        add_metrics("SARIMA", actual_val, forecast_val)

                elif model_choice == "AutoARIMA":
                    with st.spinner("Running AutoARIMA Model..."):
                        if processed_data['Close'].dropna().empty:
                            st.error("❗ Cannot run AutoARIMA: 'Close' column is empty after preprocessing.")
                            st.stop()

                        model = AutoARIMA_Model(processed_data)
                        model.fit_model()
                        forecast_val = model.forecast(steps=forecast_days)
                        actual_val, forecast_val = align_forecast_actual(actual_series, forecast_val)

                        plot_actual_vs_predicted(actual_val, forecast_val, title='AutoARIMA - Actual vs Predicted')
                        add_metrics("AutoARIMA", actual_val, forecast_val)

                elif model_choice == "Prophet":
                    with st.spinner("Running Prophet Model..."):
                        try:
                            model = Prophet_Model(data)
                            clean_data = data.copy().reset_index()

                            if 'Date' in clean_data.columns:
                                clean_data.rename(columns={'Date': 'ds'}, inplace=True)
                            if 'Close' in clean_data.columns:
                                clean_data.rename(columns={'Close': 'y'}, inplace=True)

                            clean_data['ds'] = pd.to_datetime(clean_data['ds'], errors='coerce')
                            clean_data['y'] = pd.to_numeric(clean_data['y'], errors='coerce')
                            clean_data.dropna(subset=['ds', 'y'], inplace=True)

                            if clean_data.empty:
                                st.warning("Prophet skipped: Data contains only NaN after cleaning.")
                            else:
                                forecast_values = model.fit_forecast(steps=forecast_days)
                                if forecast_values.size == 0:
                                    st.warning("No forecast values generated by Prophet.")
                                else:
                                    future_dates = pd.date_range(
                                        start=clean_data['ds'].iloc[-1] + pd.Timedelta(days=1),
                                        periods=forecast_days, freq='B'
                                    )
                                    forecast_series = pd.Series(forecast_values, index=future_dates)
                                    actual_val, forecast_val = align_forecast_actual(actual_series, forecast_series)
                                    plot_actual_vs_predicted(actual_val, forecast_val,
                                                             title='Prophet - Actual vs Predicted')
                                    add_metrics("Prophet", actual_val, forecast_val)
                        except Exception as e:
                            st.error(f"Prophet Forecasting Error: {e}")

                elif model_choice == "LSTM":
                    if len(processed_data) < 100:
                        st.warning("Not enough data for LSTM.")
                    else:
                        with st.spinner("Training LSTM Model..."):
                            lstm_model = LSTM_Model(processed_data)
                            X, y, scaler = lstm_model.prepare_data()
                            split_idx = int(len(X) * 0.8)
                            X_train, X_test = X[:split_idx], X[split_idx:]
                            y_train, y_test = y[:split_idx], y[split_idx:]
                            model, history = lstm_model.train_model(X_train, y_train)
                            y_pred_scaled = model.predict(X_test)
                            y_pred = scaler.inverse_transform(y_pred_scaled)
                            y_test_actual = scaler.inverse_transform(y_test.reshape(-1, 1))
                            actual_val, forecast_val = align_forecast_actual(
                                pd.Series(y_test_actual.flatten()), pd.Series(y_pred.flatten())
                            )
                            plot_actual_vs_predicted(actual_val, forecast_val, title='LSTM - Actual vs Predicted')
                            add_metrics("LSTM", actual_val, forecast_val)

                # Show model comparison
                metrics_df = pd.DataFrame(metrics_list)
                if not metrics_df.empty:
                    st.plotly_chart(plot_model_performance(metrics_df), use_container_width=True)
                else:
                    st.warning("⚠️ No model metrics were generated.")

            except Exception as e:
                st.toast("🚨 Forecasting Error. Check logs for details.", icon="❗")
                st.exception(e)

        # Seasonality and Trend Decomposition
        with st.expander("🌊 Seasonality Analysis", expanded=False):
            col1, col2 = st.columns(2)
            with col1:
                freq = st.selectbox(
                    "Decomposition Frequency",
                    options=['D', 'B', 'W', 'M'],
                    index=1,
                    help="D=Daily, B=Business Days, W=Weekly, M=Monthly"
                )
            with col2:
                model_type = st.selectbox(
                    "Decomposition Model",
                    options=['additive', 'multiplicative'],
                    index=0
                )

            decomp_fig = plot_seasonality_trend_decomposition(
                processed_data,
                freq=freq,
                model=model_type
            )

            if decomp_fig:
                st.plotly_chart(decomp_fig, use_container_width=True)
            else:
                st.warning("Could not perform seasonal decomposition with these parameters.")

        # Correlation Heatmap
        st.subheader("Correlation Heatmap")
        plot_correlation_heatmap(processed_data)

        with st.expander("🏆 Model Validation Leaderboard"):
            val_window_size = st.number_input("Validation Window Size (Default 90)", min_value=30, max_value=500, value=90, step=10)
            val_forecast_days = st.number_input("Forecast Steps per Iteration", min_value=1, max_value=60, value=7, step=1)
            if st.button("Run Validation Leaderboard"):
                with st.spinner("Running Validation (May take time)..."):
                    model_dict = {"ARIMA": ARIMA_Model, "SARIMA": SARIMA_Model, "AutoARIMA": AutoARIMA_Model, "Prophet": Prophet_Model}
                    leaderboard_df = run_validation_loop(model_dict, processed_data, steps=val_forecast_days, window_size=val_window_size)
                    st.success("Validation Completed!")
                    st.dataframe(leaderboard_df)

if __name__ == "__main__":
    run_app()

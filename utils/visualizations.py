import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
import seaborn as sns
import streamlit as st
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import seasonal_decompose
import plotly.graph_objects as go

def plot_candlestick(data):
    if all(col in data.columns for col in ['Open', 'High', 'Low', 'Close']):
        fig = go.Figure(data=[go.Candlestick(
            x=data.index,
            open=data['Open'], high=data['High'],
            low=data['Low'], close=data['Close']
        )])
        fig.update_layout(
            title='Stock Price Candlestick',
            xaxis_title='Date',
            yaxis_title='Price'
        )
    else:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=data.index,
            y=data['Close'],
            mode='lines',
            name='Close Price'
        ))
        fig.update_layout(
            title='Stock Price Line Chart',
            xaxis_title='Date',
            yaxis_title='Price'
        )
    return fig

def plot_evaluation(y_true, y_pred, title='Model Evaluation'):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(y_true, label='Actual', color='blue')
    ax.plot(y_pred, label='Predicted', color='orange', linestyle='--')
    ax.set_title(title)
    ax.set_xlabel('Time')
    ax.set_ylabel('Stock Price')
    ax.legend()
    ax.grid(True)
    st.pyplot(fig, clear_figure=True)
    return fig

def plot_acf_pacf(series, lags=40):
    cleaned_series = series.dropna()
    if cleaned_series.empty:
        st.warning("Cannot plot ACF/PACF — input series is empty after dropping NaNs.")
        return None

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    plot_acf(cleaned_series, lags=lags, ax=axes[0])
    plot_pacf(cleaned_series, lags=lags, ax=axes[1])
    axes[0].set_title('Autocorrelation (ACF)')
    axes[1].set_title('Partial Autocorrelation (PACF)')
    st.pyplot(fig, clear_figure=True)
    return fig

def plot_actual_vs_predicted(actual, predicted, title='Actual vs Predicted'):
    actual = pd.Series(actual).reset_index(drop=True)
    predicted = pd.Series(predicted).reset_index(drop=True)

    forecast_index = range(len(actual), len(actual) + len(predicted))

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(actual.index, actual, label='Actual', color='blue', linewidth=2)
    ax.plot(forecast_index, predicted, label='Predicted', color='orange', linestyle='--', linewidth=2)
    ax.set_title(title)
    ax.set_xlabel('Time Step')
    ax.set_ylabel('Stock Price')
    ax.legend()
    ax.grid(True)
    st.pyplot(fig, clear_figure=True)
    return fig

# New Functions

def plot_interactive_time_series(data, title='Interactive Time Series Plot'):
    fig = px.line(data, x=data.index, y='Close', title=title)
    fig.update_traces(mode='lines+markers')
    fig.update_layout(xaxis_title='Date', yaxis_title='Price')
    return fig

def plot_model_performance(metrics_df):
    fig = px.bar(metrics_df, x='Model', y=['MAE', 'RMSE', 'MAPE'], barmode='group', title='Model Performance Comparison')
    fig.update_layout(yaxis_title='Error Metrics', xaxis_title='Models')
    return fig

def plot_feature_importance(importances, feature_names):
    fig = px.bar(x=feature_names, y=importances, title='Feature Importance', labels={'x': 'Features', 'y': 'Importance'})
    return fig

def plot_forecast_uncertainty(forecast_df):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=forecast_df['ds'], y=forecast_df['yhat'], mode='lines', name='Forecast'))
    fig.add_trace(go.Scatter(x=forecast_df['ds'], y=forecast_df['yhat_lower'], mode='lines', name='Lower Bound', line=dict(dash='dash')))
    fig.add_trace(go.Scatter(x=forecast_df['ds'], y=forecast_df['yhat_upper'], mode='lines', name='Upper Bound', line=dict(dash='dash')))
    fig.update_layout(title='Forecast with Uncertainty Intervals', xaxis_title='Date', yaxis_title='Price')
    return fig


def plot_seasonality_trend_decomposition(data, freq='W', model='additive'):
    try:
        # Force specified frequency and fill missing values
        data = data.asfreq(freq)
        data = data.fillna(method='ffill').fillna(method='bfill')

        # Make sure we have enough data points
        if len(data) < 2 * {'D': 7, 'B': 5, 'W': 4, 'M': 12}[freq]:
            raise ValueError(
                f"Need at least {2 * {'D': 7, 'B': 5, 'W': 4, 'M': 12}[freq]} data points for {freq} frequency")

        decomp = seasonal_decompose(
            data['Close'],
            period={'D': 7, 'B': 5, 'W': 4, 'M': 12}[freq],
            model=model,
            extrapolate_trend='freq'
        )

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=decomp.trend.index, y=decomp.trend,
                                 name='Trend', line=dict(color='blue')))
        fig.add_trace(go.Scatter(x=decomp.seasonal.index, y=decomp.seasonal,
                                 name='Seasonal', line=dict(color='green')))
        fig.add_trace(go.Scatter(x=decomp.resid.index, y=decomp.resid,
                                 name='Residual', line=dict(color='red')))

        fig.update_layout(
            title=f'Seasonal Decomposition ({freq}, {model})',
            xaxis_title='Date',
            hovermode='x'
        )
        return fig

    except Exception as e:
        st.error(f"Decomposition failed: {str(e)}")
        return None


def plot_correlation_heatmap(data):
    corr = data.corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap='coolwarm', ax=ax)
    plt.title('Correlation Heatmap')
    st.pyplot(fig)

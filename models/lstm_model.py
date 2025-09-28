import numpy as np
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

class LSTM_Model:
    def __init__(self, data, column='Close', lookback=60):
        self.data = data
        self.column = column
        self.lookback = lookback

    def prepare_data(self):
        scaler = MinMaxScaler()
        scaled = scaler.fit_transform(self.data[[self.column]])
        X, y = [], []
        for i in range(self.lookback, len(scaled)):
            X.append(scaled[i - self.lookback:i, 0])
            y.append(scaled[i, 0])
        X, y = np.array(X), np.array(y)
        X = np.reshape(X, (X.shape[0], X.shape[1], 1))
        return X, y, scaler

    def build_model(self):
        model = Sequential([
            LSTM(50, return_sequences=True, input_shape=(self.lookback, 1)),
            Dropout(0.2),
            LSTM(50, return_sequences=True),
            Dropout(0.2),
            LSTM(50),
            Dropout(0.2),
            Dense(1)
        ])
        model.compile(optimizer='adam', loss='mse')
        return model

    def train_model(self, X, y, epochs=20, batch_size=32):
        model = self.build_model()
        es = EarlyStopping(monitor='loss', patience=10)
        history = model.fit(X, y, epochs=epochs, batch_size=batch_size, callbacks=[es])
        return model, history

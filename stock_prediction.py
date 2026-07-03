import yfinance as yf
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error
print("Downloading stock data...")
data = yf.download("AAPL", start="2020-01-01", end="2025-01-01")
close_prices = data[['Close']].values
scaler = MinMaxScaler()
scaled = scaler.fit_transform(close_prices)
X = []
y = []
window = 30
for i in range(window, len(scaled)):
    X.append(scaled[i-window:i].flatten())
    y.append(scaled[i][0])
X = np.array(X)
y = np.array(y)
split = int(len(X) * 0.8)
X_train = X[:split]
X_test = X[split:]
y_train = y[:split]
y_test = y[split:]
print("Training model...")
model = MLPRegressor(
    hidden_layer_sizes=(128, 64, 32),
    activation='relu',
    solver='adam',
    max_iter=500,
    random_state=42
)
model.fit(X_train, y_train)
predictions = model.predict(X_test)
predictions = predictions.reshape(-1, 1)
actual = y_test.reshape(-1, 1)
predictions = scaler.inverse_transform(predictions)
actual = scaler.inverse_transform(actual)
mse = mean_squared_error(actual, predictions)
print(f"MSE: {mse}")
plt.figure(figsize=(12, 6))
plt.plot(actual, label="Actual")
plt.plot(predictions, label="Predicted")
plt.title("Stock Price Prediction using Multi-Layer Perceptron")
plt.xlabel("Days")
plt.ylabel("Price")
plt.legend()
plt.show()
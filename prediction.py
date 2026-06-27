import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.preprocessing import MinMaxScaler

# Alias for load_model
load_model = tf.keras.models.load_model

# ======================================
# Load processed dataset
# ======================================
df = pd.read_csv("data/processed_stock_data.csv")

# Remove rows with NaN values
df = df.dropna()

print("Dataset Shape:", df.shape)

# ======================================
# Normalize Close prices
# ======================================
scaler = MinMaxScaler(feature_range=(0, 1))

scaled_data = scaler.fit_transform(
    df[['Close']]
)

# ======================================
# Create sequences
# ======================================
X = []
y = []

for i in range(60, len(scaled_data)):
    X.append(scaled_data[i-60:i, 0])
    y.append(scaled_data[i, 0])

X = np.array(X)
y = np.array(y)

# Reshape for LSTM
X = X.reshape(
    X.shape[0],
    X.shape[1],
    1
)

print("X shape:", X.shape)
print("y shape:", y.shape)

# ======================================
# Load trained model
# ======================================
print("\nLoading model...")

model = load_model(
    "models/lstm_model.keras"
)

print("Model loaded successfully!")

# ======================================
# Predict stock prices
# ======================================
print("\nGenerating predictions...")

predictions = model.predict(X)

# Convert predictions back
predictions = scaler.inverse_transform(
    predictions
)

actual_prices = scaler.inverse_transform(
    y.reshape(-1, 1)
)

# ======================================
# Plot Actual vs Predicted
# ======================================
plt.figure(figsize=(12, 6))

plt.plot(
    actual_prices,
    label="Actual Price"
)

plt.plot(
    predictions,
    label="Predicted Price"
)

plt.title(
    "Stock Price Prediction using LSTM"
)

plt.xlabel("Days")
plt.ylabel("Stock Price")
plt.legend()

plt.savefig(
    "graphs/prediction_graph.png"
)

plt.show()

# ======================================
# Print Results
# ======================================
print("\nActual shape:", actual_prices.shape)
print("Prediction shape:", predictions.shape)

print("\nFirst 10 Predictions:\n")

for i in range(10):
    print(
        f"Actual: {actual_prices[i][0]:.2f}    "
        f"Predicted: {predictions[i][0]:.2f}"
    )

print("\n✅ Prediction completed successfully!")
print("✅ Graph saved as: graphs/prediction_graph.png")
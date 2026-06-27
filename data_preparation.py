import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

# Load processed data
df = pd.read_csv("data/processed_stock_data.csv")

# Remove rows with NaN values
df = df.dropna()

# Normalize Close prices
scaler = MinMaxScaler(feature_range=(0,1))

scaled_data = scaler.fit_transform(
    df[['Close']]
)

# Create sequences
X = []
y = []

for i in range(60, len(scaled_data)):
    X.append(
        scaled_data[i-60:i, 0]
    )
    y.append(
        scaled_data[i, 0]
    )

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

# Save arrays
np.save("data/X_train.npy", X)
np.save("data/y_train.npy", y)

print("\n✅ Data preparation completed!")
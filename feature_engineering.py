import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv(
    "data/stock_data.csv",
    skiprows=2
)

df.columns = [
    'Date',
    'Close',
    'High',
    'Low',
    'Open',
    'Volume'
]

# Convert to numeric
for col in ['Close','High','Low','Open','Volume']:
    df[col] = pd.to_numeric(df[col])

# Moving averages
df['MA50'] = df['Close'].rolling(50).mean()
df['MA200'] = df['Close'].rolling(200).mean()

# RSI calculation
delta = df['Close'].diff()

gain = delta.where(delta > 0, 0)
loss = -delta.where(delta < 0, 0)

avg_gain = gain.rolling(14).mean()
avg_loss = loss.rolling(14).mean()

rs = avg_gain / avg_loss

df['RSI'] = 100 - (100 / (1 + rs))

print(df[['Close','MA50','MA200','RSI']].head(20))

# Plot moving averages
plt.figure(figsize=(12,6))

plt.plot(df['Close'], label='Close')
plt.plot(df['MA50'], label='MA50')
plt.plot(df['MA200'], label='MA200')

plt.legend()

plt.savefig(
    "graphs/moving_average.png"
)

plt.show()

# Save updated data
df.to_csv(
    "data/processed_stock_data.csv",
    index=False
)

print("\n✅ Feature engineering completed!")
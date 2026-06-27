import pandas as pd
import matplotlib.pyplot as plt

# Read CSV and skip the first two rows
df = pd.read_csv(
    "data/stock_data.csv",
    skiprows=2
)

# Rename columns
df.columns = [
    'Date',
    'Close',
    'High',
    'Low',
    'Open',
    'Volume'
]

# Convert columns to numeric
df['Close'] = pd.to_numeric(df['Close'])
df['High'] = pd.to_numeric(df['High'])
df['Low'] = pd.to_numeric(df['Low'])
df['Open'] = pd.to_numeric(df['Open'])
df['Volume'] = pd.to_numeric(df['Volume'])

print(df.head())

print("\nMissing Values:")
print(df.isnull().sum())

# Plot closing prices
plt.figure(figsize=(12,6))
plt.plot(df['Close'])

plt.title("Apple Stock Closing Price")
plt.xlabel("Days")
plt.ylabel("Price")

plt.savefig("graphs/closing_price.png")
plt.show()

print("\n✅ Graph saved successfully!")
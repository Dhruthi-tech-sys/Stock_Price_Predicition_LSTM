import yfinance as yf
import pandas as pd

# Download Apple stock data
stock = yf.download(
    "AAPL",
    start="2015-01-01",
    end="2025-01-01"
)

# Display first few rows
print(stock.head())

# Display dataset shape
print("\nShape:", stock.shape)

# Save data
stock.to_csv("data/stock_data.csv")

print("\n✅ Data saved successfully!")
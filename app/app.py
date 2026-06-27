import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Stock Price Prediction",
    layout="wide"
)

st.title("📈 Stock Price Trend Prediction using LSTM")

# Load data
df = pd.read_csv(
    "data/processed_stock_data.csv"
)

st.subheader("Dataset Preview")
st.dataframe(df.head())

# Plot closing price
st.subheader("Closing Price Trend")

fig, ax = plt.subplots(figsize=(10,5))

ax.plot(df['Close'])

ax.set_xlabel("Days")
ax.set_ylabel("Price")

st.pyplot(fig)

# Display graphs
st.subheader("Moving Average Graph")
st.image("graphs/moving_average.png")

st.subheader("Training Loss Graph")
st.image("graphs/training_loss.png")

st.subheader("Prediction Graph")
st.image("graphs/prediction_graph.png")

# Show latest stock value
st.subheader("Latest Stock Price")

latest = df['Close'].iloc[-1]

st.metric(
    label="Latest Apple Stock Price",
    value=f"${latest:.2f}"
)

st.success(
    "LSTM Stock Prediction Project Completed Successfully!"
)
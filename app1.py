# Apple Stock Price Forecast App (LSTM)

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
import joblib
from datetime import timedelta


# Page Config

st.set_page_config(page_title="Apple Stock Forecast (LSTM)", layout="wide")
st.title(" Apple Stock Price Forecast using LSTM")
st.write("This app loads a trained LSTM model to predict Apple stock prices for the next 30 days.")


# Load Model and Scaler

@st.cache_resource
def load_assets():
    model = load_model("final_lstm_model.h5", compile=False)
    scaler = joblib.load("scaler_lstm.pkl")
    return model, scaler

model, scaler = load_assets()
st.success("LSTM Model and Scaler Loaded Successfully!")


#  Upload or Use Default Data

uploaded_file = st.file_uploader("Upload Apple stock CSV (Date, Close)", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
else:
    st.info("Using sample Apple dataset (AAPL.csv)...")
    df = pd.read_csv("AAPL.csv")

# Ensure proper structure
df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values('Date')
df = df[['Date', 'Close']]

# Prepare Data for Prediction

last_60_days = df['Close'].values[-60:]
scaled_data = scaler.transform(last_60_days.reshape(-1, 1))

X_input = []
X_input.append(scaled_data)
X_input = np.array(X_input)
X_input = np.reshape(X_input, (X_input.shape[0], X_input.shape[1], 1))

# Predict Next 30 Days

n_future = 30
predicted_prices = []
current_input = scaled_data.copy()

for _ in range(n_future):
    X_pred = np.reshape(current_input[-60:], (1, 60, 1))
    pred = model.predict(X_pred, verbose=0)
    predicted_prices.append(pred[0][0])
    current_input = np.append(current_input, pred)[-60:]  # Slide window

# Inverse transform predictions
predicted_prices = np.array(predicted_prices).reshape(-1, 1)
predicted_prices = scaler.inverse_transform(predicted_prices)


# Generate Future Dates

last_date = df['Date'].iloc[-1]
future_dates = [last_date + timedelta(days=i) for i in range(1, n_future + 1)]
future_df = pd.DataFrame({'Date': future_dates, 'Predicted Close': predicted_prices.flatten()})


# Visualization

st.subheader("Forecast Visualization")

fig, ax = plt.subplots(figsize=(12,6))
ax.plot(df['Date'], df['Close'], label='Historical Close', color='blue')
ax.plot(future_df['Date'], future_df['Predicted Close'], label='Forecast (Next 30 Days)', color='red', linestyle='dashed')
ax.set_xlabel("Date")
ax.set_ylabel("Close Price ($)")
ax.legend()
st.pyplot(fig)


#  Forecast Data

st.subheader("Next 30-Day Forecast")
st.dataframe(future_df.style.format({"Predicted Close": "{:.2f}"}))


# Download Option

csv = future_df.to_csv(index=False).encode('utf-8')
st.download_button(
    label="📥 Download Forecast CSV",
    data=csv,
    file_name="apple_stock_forecast_next_30_days.csv",
    mime="text/csv"
)

st.success("Forecast generation complete!")

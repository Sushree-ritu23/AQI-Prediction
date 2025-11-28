import streamlit as st
import pandas as pd
import numpy as np
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt

# -------------------- PAGE CONFIG --------------------
st.set_page_config(page_title="AQI Prediction", layout="centered")
st.title("🌫️ Air Quality Index Prediction (Hybrid LSTM + XGBoost)")
st.markdown("Upload pollutant data and predict next-day AQI using your trained model (AQI.h5).")

# -------------------- FILE UPLOAD --------------------
uploaded_file = st.file_uploader("📁 Upload pollutant CSV file", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.success("✅ File uploaded successfully!")

    # -------------------- DATA PREPROCESSING --------------------
    df['Timestamp'] = pd.to_datetime(df['Timestamp'])
    df = df.set_index('Timestamp')

    pollutants = ['PM2.5 (µg/m³)', 'PM10 (µg/m³)', 'NO2 (µg/m³)',
                  'SO2 (µg/m³)', 'CO (mg/m³)', 'Ozone (µg/m³)', 'NH3 (µg/m³)']

    df = df[pollutants].resample('D').mean()
    df = df.interpolate()

    # scale data
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(df)
    scaled_df = pd.DataFrame(scaled, columns=pollutants, index=df.index)

    seq_len = 7
    X = []
    for i in range(seq_len, len(scaled_df)):
        X.append(scaled_df.iloc[i - seq_len:i].values)
    X = np.array(X)

    # -------------------- LOAD TRAINED MODEL --------------------
    st.subheader("🤖 Loading Your Trained Model")
    try:
        model = load_model("AQI_Prediction.h5", compile=False)

        st.success("✅ Model loaded successfully!")
    except Exception as e:
        st.error(f"Model loading failed: {e}")
        st.stop()

    # -------------------- PREDICTION --------------------
    preds = model.predict(X)
    df_pred = df.iloc[seq_len:].copy()
    df_pred['Predicted_AQI'] = preds

    # classify AQI
    def classify_aqi(aqi):
        if aqi <= 50: return 'Good'
        elif aqi <= 100: return 'Moderate'
        elif aqi <= 200: return 'Unhealthy'
        elif aqi <= 300: return 'Very Unhealthy'
        else: return 'Hazardous'

    df_pred['AQI_Class'] = df_pred['Predicted_AQI'].apply(classify_aqi)

    # -------------------- VISUALIZATION --------------------
    st.subheader("Predicted AQI Trend")
    plt.figure(figsize=(10, 5))
    plt.plot(df_pred.index, df_pred['Predicted_AQI'], label='Predicted AQI', color='red')
    plt.legend();st.pyplot(plt)

    st.subheader("🌤️ Latest AQI Prediction")
    latest_aqi = float(df_pred['Predicted_AQI'].iloc[-1])
    latest_class = df_pred['AQI_Class'].iloc[-1]
    st.metric(label="Predicted AQI", value=f"{latest_aqi:.2f}")
    st.success(f"Predicted AQI Category: **{latest_class}**")

    # download predictions
    csv = df_pred.to_csv().encode('utf-8')
    st.download_button("⬇️ Download Predictions", csv, "Predicted_AQI.csv", "text/csv")

else:
    st.info("📥 Please upload a pollutant CSV file to start prediction.")

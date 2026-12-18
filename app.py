
import streamlit as st
import pandas as pd
import joblib
import os

# Page configuration
st.set_page_config(
    page_title="Drought Risk Prediction",
    page_icon="🌦️",
    layout="centered"
)

st.title("🌦️ Drought Risk Prediction System")
st.write("Machine Learning Based Drought Risk Analysis")

MODEL_FILE = "drought_risk_model.joblib"
DATA_FILE = "drought_risk_700_rows.csv"
HISTORY_FILE = "drought_prediction_history.csv"

# Load model
if not os.path.exists(MODEL_FILE):
    st.error("Model file not found. Please train the model first.")
    st.stop()

model = joblib.load(MODEL_FILE)

# Navigation
page = st.sidebar.selectbox(
    "Navigation",
    [
        "Home",
        "Drought Risk Prediction",
        "Dataset",
        "Prediction History"
    ]
)

# ==========================================
# HOME PAGE
# ==========================================

if page == "Home":

    st.subheader("Welcome!")

    st.write("""
    This application predicts drought risk using
    machine learning and environmental conditions.

    Features:
    - Drought risk prediction
    - Rainfall analysis
    - Soil moisture analysis
    - Weather condition analysis
    - Prediction history
    """)

    if os.path.exists(DATA_FILE):

        df = pd.read_csv(DATA_FILE)

        col1, col2 = st.columns(2)

        col1.metric("Total Records", len(df))
        col2.metric("Total Features", len(df.columns) - 1)

# ==========================================
# PREDICTION PAGE
# ==========================================

elif page == "Drought Risk Prediction":

    st.subheader("Enter Environmental Details")

    rainfall = st.number_input(
        "Rainfall in Last 30 Days (mm)",
        0.0, 250.0, 100.0
    )

    rainfall_deviation = st.number_input(
        "Rainfall Deviation (%)",
        -80.0, 80.0, -20.0
    )

    temperature = st.number_input(
        "Temperature (°C)",
        18.0, 45.0, 30.0
    )

    humidity = st.number_input(
        "Humidity (%)",
        15.0, 95.0, 50.0
    )

    soil_moisture = st.number_input(
        "Soil Moisture (%)",
        5.0, 85.0, 40.0
    )

    ndvi = st.number_input(
        "Vegetation Index (NDVI)",
        0.05, 0.90, 0.45
    )

    evapotranspiration = st.number_input(
        "Evapotranspiration (mm/day)",
        1.0, 9.0, 5.0
    )

    dry_days = st.number_input(
        "Consecutive Dry Days",
        0, 60, 15
    )

    groundwater = st.number_input(
        "Groundwater Depth (metres)",
        1.0, 30.0, 10.0
    )

    reservoir = st.number_input(
        "Reservoir Storage (%)",
        0.0, 100.0, 50.0
    )

    wind_speed = st.number_input(
        "Wind Speed (km/h)",
        0.0, 35.0, 10.0
    )

    if st.button("Predict Drought Risk"):

        input_data = pd.DataFrame([{
            "rainfall_30d_mm": rainfall,
            "rainfall_deviation_pct": rainfall_deviation,
            "temperature_c": temperature,
            "humidity_pct": humidity,
            "soil_moisture_pct": soil_moisture,
            "ndvi": ndvi,
            "evapotranspiration_mm_day": evapotranspiration,
            "consecutive_dry_days": dry_days,
            "groundwater_depth_m": groundwater,
            "reservoir_storage_pct": reservoir,
            "wind_speed_kmh": wind_speed
        }])

        # Predict risk
        prediction = model.predict(input_data)[0]

        probabilities = model.predict_proba(input_data)[0]
        classes = model.classes_

        confidence = probabilities[
            list(classes).index(prediction)
        ]

        st.subheader("Drought Prediction Result")

        if prediction == "High":
            st.error("HIGH DROUGHT RISK")

        elif prediction == "Moderate":
            st.warning("MODERATE DROUGHT RISK")

        else:
            st.success("LOW DROUGHT RISK")

        st.write("Predicted Risk:", prediction)

        st.write(
            "Model Confidence:",
            f"{confidence * 100:.2f}%"
        )

        # Save prediction history
        history_row = input_data.copy()

        history_row["predicted_drought_risk"] = prediction

        history_row["confidence_pct"] = round(
            confidence * 100, 2
        )

        if os.path.exists(HISTORY_FILE):

            old_history = pd.read_csv(HISTORY_FILE)

            history = pd.concat(
                [old_history, history_row],
                ignore_index=True
            )

        else:
            history = history_row

        history.to_csv(HISTORY_FILE, index=False)

        st.info("Prediction saved successfully!")

# ==========================================
# DATASET PAGE
# ==========================================

elif page == "Dataset":

    st.subheader("Drought Risk Dataset")

    if os.path.exists(DATA_FILE):

        df = pd.read_csv(DATA_FILE)

        st.write("Dataset Shape:", df.shape)

        st.dataframe(
            df,
            use_container_width=True
        )

        st.download_button(
            "Download Dataset",
            df.to_csv(index=False),
            "drought_risk_700_rows.csv",
            "text/csv"
        )

    else:
        st.error("Dataset file not found.")

# ==========================================
# PREDICTION HISTORY PAGE
# ==========================================

elif page == "Prediction History":

    st.subheader("Previous Drought Predictions")

    if os.path.exists(HISTORY_FILE):

        history = pd.read_csv(HISTORY_FILE)

        st.dataframe(
            history,
            use_container_width=True
        )

        st.download_button(
            "Download Prediction History",
            history.to_csv(index=False),
            "drought_prediction_history.csv",
            "text/csv"
        )

        if st.button("Clear History"):

            os.remove(HISTORY_FILE)

            st.success("History cleared!")

            st.rerun()

    else:
        st.info("No prediction history available.")

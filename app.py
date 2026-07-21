import streamlit as st
import pandas as pd
import joblib

# Load model, scaler and columns
model = joblib.load("SVC_HEART.pkl")
scaler = joblib.load("scaler.pkl")
columns = joblib.load("columns.pkl")

st.set_page_config(page_title="Heart Disease Prediction", page_icon="❤️")

st.title("❤️ Heart Disease Prediction")
st.write("Enter the patient details below.")

# ===========================
# Inputs
# ===========================

age = st.slider("Age", 18, 100, 40)

sex = st.selectbox("Sex", ["M", "F"])

chest_pain = st.selectbox(
    "Chest Pain Type",
    ["ATA", "NAP", "ASY", "TA"]
)

resting_bp = st.slider(
    "Resting Blood Pressure",
    80, 200, 120
)

cholesterol = st.slider(
    "Cholesterol",
    0, 600, 200
)

fasting_bs = st.selectbox(
    "Fasting Blood Sugar >120",
    [0, 1]
)

resting_ecg = st.selectbox(
    "Resting ECG",
    ["Normal", "ST", "LVH"]
)

max_hr = st.slider(
    "Maximum Heart Rate",
    60, 220, 150
)

exercise_angina = st.selectbox(
    "Exercise Angina",
    ["N", "Y"]
)

oldpeak = st.slider(
    "Oldpeak",
    0.0,
    6.0,
    1.0
)

st_slope = st.selectbox(
    "ST Slope",
    ["Up", "Flat", "Down"]
)

# ===========================
# Prediction
# ===========================

if st.button("Predict"):

    # Encode label encoded columns
    sex = 1 if sex == "M" else 0
    exercise_angina = 1 if exercise_angina == "Y" else 0

    raw_input = {
        "Age": age,
        "Sex": sex,
        "RestingBP": resting_bp,
        "Cholesterol": cholesterol,
        "FastingBS": fasting_bs,
        "MaxHR": max_hr,
        "ExerciseAngina": exercise_angina,
        "Oldpeak": oldpeak,

        "ChestPainType_ASY": 0,
        "ChestPainType_ATA": 0,
        "ChestPainType_NAP": 0,
        "ChestPainType_TA": 0,

        "RestingECG_LVH": 0,
        "RestingECG_Normal": 0,
        "RestingECG_ST": 0,

        "ST_Slope_Down": 0,
        "ST_Slope_Flat": 0,
        "ST_Slope_Up": 0
    }

    raw_input["ChestPainType_" + chest_pain] = 1
    raw_input["RestingECG_" + resting_ecg] = 1
    raw_input["ST_Slope_" + st_slope] = 1

    input_df = pd.DataFrame([raw_input])

    # Match training columns
    input_df = input_df.reindex(columns=columns, fill_value=0)

    # Scale
    input_scaled = scaler.transform(input_df)

    prediction = model.predict(input_scaled)[0]

    if prediction == 1:
        st.error("⚠️ High Risk of Heart Disease")
    else:
        st.success("✅ Low Risk of Heart Disease")
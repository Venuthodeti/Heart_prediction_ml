import streamlit as st
import pandas as pd
import joblib

model=joblib.load('SVC_HEART.pkl')
scaler=joblib.load('scaler.pkl')
expected_columns=joblib.load('columns.pkl')

st.title('Heart Disease Prediction by venu 💓 ')
st.markdown("Provide the following details ")
age=st.slider('Age', 18, 100, 40)
sex=st.selectbox("sex",["M","F"])
chest_pain=st.selectbox("chest pain type",["ATA","NAP","TA","ASY"])
resting_bp=st.slider('Resting Blood Pressure', 80, 200, 120)
cholesterol=st.slider('Cholesterol', 100, 600, 200)
fasting_blood_sugar=st.selectbox("Fasting Blood Sugar > 120 mg/dl",[0,1])
resting_ecg=st.selectbox("Resting ECG results",["Normal","ST","LVH"])
max_hr=st.slider('Maximum Heart Rate', 60, 220, 150)
exercise_angina=st.selectbox("Exercise Induced Angina",["Y","N"])
oldpeak=st.slider('Oldpeak', 0.0, 6.0, 1.0)
st_slope=st.selectbox("ST Slope",["Up","Flat","Down"])

if st.button('Predict'):
    raw_input = {
        'Age': age,
        'RestingBP': resting_bp,
        'Cholesterol': cholesterol,
        'FastingBS': fasting_blood_sugar,
        'MaxHR': max_hr,
        'Oldpeak': oldpeak,
        'Sex'+ sex: 1,
        'ChestPainType'+ chest_pain: 1,
        'RestingECG'+ resting_ecg: 1,
        'ExerciseAngina'+ exercise_angina: 1,
        'ST_Slope'+ st_slope: 1
    }
    input_df = pd.DataFrame([raw_input])
    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0
    input_df = input_df[expected_columns]
    scaled_input = scaler.transform(input_df)
    prediction = model.predict(scaled_input)[0]
    if prediction == 1:
        st.error("⚠️The model predicts that you have heart disease. Please consult a doctor for further evaluation.")
    else:
        st.success("✅The model predicts that you do not have heart disease. However, please consult a doctor for a comprehensive evaluation.")
    
    st.write(expected_columns)
    print(expected_columns)
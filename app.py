import streamlit as st
import joblib
import numpy as np

#load the model
model = joblib.load('student_model.pkl')


st.title("Student Pass/Fail Prediction")


# User Inputs
attendance = st.slider("Attendance (%)", 40, 100, 75)
past_score = st.slider("Past Exam Score", 30, 100, 60)
hours_study = st.slider("Hours of Study per Week", 0, 8, 3)

# Prediction button
if st.button("Predict"):

    import pandas as pd

    input_data = pd.DataFrame({
    "Attendance": [attendance],
    "PastScore": [past_score],
    "HoursStudy": [hours_study]
})

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]


    if prediction == 1:
        st.success(f"Prediction: PASS 🎉 (Confidence: {probability:.2f})")
    else:
        st.error(f"Prediction: FAIL ❌ (Confidence: {1 - probability:.2f})")
import streamlit as st
import joblib
import numpy as np

# 1. Load the model cleanly
model = joblib.load('student_model.pkl')

# 2. Build the Streamlit UI
st.title("AI Student Performance Predictor")

study_hours = st.slider("Study Hours", 1, 12)
attendance = st.slider("Attendance", 0, 100)
sleep_hours = st.slider("Sleep Hours", 1, 12)
assignment_score = st.slider("Assignment Score", 0, 100)
internet_usage = st.slider("Internet Usage", 0, 10)
previous_marks = st.slider("Previous Marks", 0, 100)
participation = st.slider("Participation", 1, 10)
stress_level = st.slider("Stress Level", 1, 10)

# Calculate Study_Efficiency exactly how you did in your dataset
study_efficiency = study_hours * sleep_hours

# 3. Organize inputs matching the exact 9 features your model expects
input_data = np.array([[
    study_hours, 
    attendance, 
    sleep_hours, 
    assignment_score, 
    internet_usage, 
    previous_marks, 
    participation, 
    stress_level,
    study_efficiency
]])

# 4. Make prediction and display it
prediction = model.predict(input_data)
st.subheader(f"Predicted Marks: {prediction[0]:.2f}")

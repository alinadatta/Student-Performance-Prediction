
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Load trained model
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "student_performance_model.pkl"

model = joblib.load(MODEL_PATH)

# Page configuration
st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="centered"
)

st.title("🎓 Student Performance Prediction")
st.write(
    "Predict student academic performance using "
    "academic, demographic and behavioural factors."
)

st.divider()

st.subheader("Enter Student Information")

with st.form("student_form"):

    st.markdown("### Demographic Information")

    col1, col2 = st.columns(2)

    with col1:
        school = st.selectbox("School", ["GP", "MS"])
        sex = st.selectbox("Gender", ["F", "M"])
        age = st.slider("Age", 15, 22, 17)
        address = st.selectbox("Address", ["U", "R"])
        famsize = st.selectbox("Family Size", ["GT3", "LE3"])
        Pstatus = st.selectbox("Parents' Cohabitation", ["T", "A"])

    with col2:
        Medu = st.selectbox("Mother's Education", [0, 1, 2, 3, 4])
        Fedu = st.selectbox("Father's Education", [0, 1, 2, 3, 4])
        Mjob = st.selectbox(
            "Mother's Job",
            ["teacher", "health", "services", "at_home", "other"]
        )
        Fjob = st.selectbox(
            "Father's Job",
            ["teacher", "health", "services", "at_home", "other"]
        )
        reason = st.selectbox(
            "Reason for Choosing School",
            ["home", "reputation", "course", "other"]
        )
        guardian = st.selectbox(
            "Guardian",
            ["mother", "father", "other"]
        )

    st.markdown("### Academic Information")

    col1, col2 = st.columns(2)

    with col1:
        traveltime = st.selectbox("Travel Time", [1, 2, 3, 4])
        studytime = st.selectbox("Weekly Study Time", [1, 2, 3, 4])
        failures = st.selectbox("Past Class Failures", [0, 1, 2, 3])
        schoolsup = st.selectbox("School Support", ["yes", "no"])
        famsup = st.selectbox("Family Support", ["yes", "no"])
        paid = st.selectbox("Extra Paid Classes", ["yes", "no"])
        higher = st.selectbox("Wants Higher Education", ["yes", "no"])
        internet = st.selectbox("Internet Access", ["yes", "no"])

    with col2:
        activities = st.selectbox("Extracurricular Activities", ["yes", "no"])
        nursery = st.selectbox("Attended Nursery School", ["yes", "no"])
        romantic = st.selectbox("In a Romantic Relationship", ["yes", "no"])
        famrel = st.slider("Family Relationship Quality", 1, 5, 4)
        freetime = st.slider("Free Time", 1, 5, 3)
        goout = st.slider("Going Out with Friends", 1, 5, 2)
        Dalc = st.slider("Workday Alcohol Consumption", 1, 5, 1)
        Walc = st.slider("Weekend Alcohol Consumption", 1, 5, 1)
        health = st.slider("Current Health", 1, 5, 4)
        absences = st.number_input(
            "Number of Absences",
            min_value=0,
            max_value=100,
            value=2
        )

    submitted = st.form_submit_button(
        "Predict Performance",
        use_container_width=True
    )

if submitted:

    student = pd.DataFrame([{
        "school": school,
        "sex": sex,
        "age": age,
        "address": address,
        "famsize": famsize,
        "Pstatus": Pstatus,
        "Medu": Medu,
        "Fedu": Fedu,
        "Mjob": Mjob,
        "Fjob": Fjob,
        "reason": reason,
        "guardian": guardian,
        "traveltime": traveltime,
        "studytime": studytime,
        "failures": failures,
        "schoolsup": schoolsup,
        "famsup": famsup,
        "paid": paid,
        "activities": activities,
        "nursery": nursery,
        "higher": higher,
        "internet": internet,
        "romantic": romantic,
        "famrel": famrel,
        "freetime": freetime,
        "goout": goout,
        "Dalc": Dalc,
        "Walc": Walc,
        "health": health,
        "absences": absences
    }])

    prediction = model.predict(student)[0]
    probabilities = model.predict_proba(student)[0]

    st.divider()
    st.subheader("Prediction Result")

    st.success(f"Predicted Performance: {prediction}")

    st.markdown("### Class Probabilities")

    probability_df = pd.DataFrame({
        "Performance": model.classes_,
        "Probability": probabilities
    })

    st.bar_chart(
        probability_df.set_index("Performance")
    )

    for category, probability in zip(
        model.classes_, probabilities
    ):
        st.write(f"**{category}:** {probability * 100:.2f}%")

    st.info(
        "This prediction is an estimate based on the trained "
        "machine learning model and should not be treated as "
        "a definitive assessment of student ability."
    )

import streamlit as st
import pickle
import numpy as np
import pandas as pd

# Page configuration
st.set_page_config(
    page_title="Titanic Survival Prediction",
    page_icon="🚢",
    layout="centered"
)

# Load KNN model
with open("knn_model.pkl", "rb") as file:
    model = pickle.load(file)

# Load scaler
with open("scaler.pkl", "rb") as file:
    scaler = pickle.load(file)

# App title
st.title("🚢 Titanic Survival Prediction")

st.write(
    "Enter passenger details below to predict "
    "whether the passenger would survive."
)

st.divider()

# Passenger details
st.subheader("Passenger Information")

Pclass = st.selectbox("Passenger Class", [1, 2, 3])

Age = st.number_input(
    "Age", min_value=0, max_value=100, value=25
)

SibSp = st.number_input(
    "Siblings / Spouse", min_value=0, max_value=10, value=0
)

Parch = st.number_input(
    "Parents / Children", min_value=0, max_value=10, value=0
)

Fare = st.number_input(
    "Ticket Fare", min_value=0.0, value=30.0
)

Sex = st.selectbox("Gender", ["Male", "Female"])

Embarked = st.selectbox("Embarked", ["C", "Q", "S"])

# Convert categorical inputs
Sex_male = 1 if Sex == "Male" else 0

Embarked_Q = 1 if Embarked == "Q" else 0
Embarked_S = 1 if Embarked == "S" else 0

# Prepare input
input_data = pd.DataFrame([[
    Pclass,
    Age,
    SibSp,
    Parch,
    Fare,
    Sex_male,
    Embarked_Q,
    Embarked_S
]], columns=[
    "Pclass", "Age", "SibSp", "Parch",
    "Fare", "Sex_male", "Embarked_Q", "Embarked_S"
])

st.divider()

# Prediction
if st.button("Predict Survival", use_container_width=True):

    scaled_input = scaler.transform(input_data)

    prediction = model.predict(scaled_input)

    st.subheader("Prediction Result")

    if prediction[0] == 1:

        st.success("🎉 Passenger is predicted to SURVIVE!")

    else:

        st.error("Passenger is predicted NOT TO SURVIVE.")

    # Survival probability
    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(scaled_input)[0]

        survival_probability = probabilities[
            list(model.classes_).index(1)
        ]

        st.subheader("Survival Probability")

        st.progress(float(survival_probability))

        st.metric(
            "Chance of Survival",
            f"{survival_probability * 100:.2f}%"
        )

    # Passenger summary
    st.subheader("Passenger Details")

    st.write(f"Gender: {Sex}")
    st.write(f"Age: {Age}")
    st.write(f"Passenger Class: {Pclass}")
    st.write(f"Fare: {Fare}")
    st.write(f"Embarked: {Embarked}")

    st.info("Prediction generated using the KNN machine learning model.")

st.divider()

st.caption("Titanic Survival Prediction | Machine Learning Project")

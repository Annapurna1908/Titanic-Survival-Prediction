from fastapi import FastAPI
import pickle
import pandas as pd

from schemas import PassengerInput

# Create FastAPI application
app = FastAPI(
    title="Titanic Survival Prediction API",
    description="Predict Titanic passenger survival using KNN",
    version="1.0"
)

# Load KNN model
with open("knn_model.pkl", "rb") as file:
    model = pickle.load(file)

# Load scaler
with open("scaler.pkl", "rb") as file:
    scaler = pickle.load(file)


# Home API
@app.get("/")
def home():
    return {
        "message": "Titanic Survival Prediction API is running"
    }


# Prediction API
@app.post("/predict")
def predict_survival(passenger: PassengerInput):

    # Convert gender
    Sex_male = 1 if passenger.Sex == "Male" else 0

    # Convert Embarked
    Embarked_Q = 1 if passenger.Embarked == "Q" else 0
    Embarked_S = 1 if passenger.Embarked == "S" else 0

    # Prepare input data
    input_data = pd.DataFrame([[
        passenger.Pclass,
        passenger.Age,
        passenger.SibSp,
        passenger.Parch,
        passenger.Fare,
        Sex_male,
        Embarked_Q,
        Embarked_S
    ]], columns=[
        "Pclass",
        "Age",
        "SibSp",
        "Parch",
        "Fare",
        "Sex_male",
        "Embarked_Q",
        "Embarked_S"
    ])

    # Scale input
    scaled_input = scaler.transform(input_data)

    # Predict
    prediction = model.predict(scaled_input)

    # Prepare result
    if prediction[0] == 1:
        result = "Survived"
    else:
        result = "Not Survived"

    # Calculate survival probability
    survival_probability = None

    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(scaled_input)[0]

        survival_probability = float(
            probabilities[list(model.classes_).index(1)]
        )

    return {
        "prediction": int(prediction[0]),
        "result": result,
        "survival_probability": survival_probability,
        "survival_percentage": (
            round(survival_probability * 100, 2)
            if survival_probability is not None
            else None
        )
    }
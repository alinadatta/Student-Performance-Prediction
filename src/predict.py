
import joblib
import pandas as pd
from pathlib import Path

# Locate the project directory
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Load the trained model
MODEL_PATH = PROJECT_DIR / "models" / "student_performance_model.pkl"

model = joblib.load(MODEL_PATH)


def predict_student(student_data):
    """
    Predict student academic performance.

    Parameters:
        student_data: Dictionary containing student attributes.

    Returns:
        Predicted performance and class probabilities.
    """

    # Convert input into DataFrame
    student_df = pd.DataFrame([student_data])

    # Generate prediction
    prediction = model.predict(student_df)[0]

    # Generate probabilities
    probabilities = model.predict_proba(student_df)[0]

    probability_results = {
        class_name: round(probability * 100, 2)
        for class_name, probability
        in zip(model.classes_, probabilities)
    }

    return prediction, probability_results


if __name__ == "__main__":

    # Example student information
    student = {
        'school': 'GP',
        'sex': 'F',
        'age': 17,
        'address': 'U',
        'famsize': 'GT3',
        'Pstatus': 'T',
        'Medu': 3,
        'Fedu': 3,
        'Mjob': 'other',
        'Fjob': 'other',
        'reason': 'course',
        'guardian': 'mother',
        'traveltime': 1,
        'studytime': 3,
        'failures': 0,
        'schoolsup': 'no',
        'famsup': 'yes',
        'paid': 'no',
        'activities': 'yes',
        'nursery': 'yes',
        'higher': 'yes',
        'internet': 'yes',
        'romantic': 'no',
        'famrel': 4,
        'freetime': 3,
        'goout': 2,
        'Dalc': 1,
        'Walc': 1,
        'health': 4,
        'absences': 2
    }

    # Make prediction
    prediction, probabilities = predict_student(student)

    print("\nSTUDENT PERFORMANCE PREDICTION")
    print("-" * 35)

    print("Predicted Performance:", prediction)

    print("\nPrediction Probabilities:")

    for category, probability in probabilities.items():
        print(f"{category}: {probability}%")

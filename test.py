# test.py

import pickle
import pandas as pd

# Load model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

# Sample input
sample = pd.DataFrame([{
    "Trip_Distance_km": 15.0,
    "Time_of_Day": "Evening",
    "Day_of_Week": "Weekday",
    "Passenger_Count": 2,
    "Traffic_Conditions": "High",
    "Weather": "Clear",
    "Base_Fare": 3.0,
    "Per_Km_Rate": 1.2,
    "Per_Minute_Rate": 0.3,
    "Trip_Duration_Minutes": 40
}])

# Predict
prediction = model.predict(sample)

print(f"Predicted Trip Price: ${prediction[0]:.2f}")
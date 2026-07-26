from flask import Flask, render_template, request
import pandas as pd
import pickle

app = Flask(__name__)

# Load model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = {
            "Trip_Distance_km": float(request.form["distance"]),
            "Time_of_Day": request.form["time"],
            "Day_of_Week": request.form["day"],
            "Passenger_Count": int(request.form["passengers"]),
            "Traffic_Conditions": request.form["traffic"],
            "Weather": request.form["weather"],
            "Base_Fare": float(request.form["base_fare"]),
            "Per_Km_Rate": float(request.form["per_km"]),
            "Per_Minute_Rate": float(request.form["per_min"]),
            "Trip_Duration_Minutes": float(request.form["duration"])
        }

        df = pd.DataFrame([data])

        prediction = model.predict(df)[0]

        return render_template(
            "index.html",
            result=f"Predicted Trip Price: ${round(prediction, 2)}"
        )

    except Exception as e:
        return f"Error: {e}"

if __name__ == "__main__":
    app.run(debug=True)
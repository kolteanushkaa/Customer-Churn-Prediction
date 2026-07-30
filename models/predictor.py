import joblib
import pandas as pd


class ChurnPredictor:

    def __init__(self):

        self.model = joblib.load(
            "models/churn_model.pkl"
        )

    def predict(self, customer_data):

        df = pd.DataFrame([customer_data])

        prediction = self.model.predict(df)[0]

        probability = self.model.predict_proba(df)[0][1]

        risk = self.risk_level(probability)

        return {

            "prediction": prediction,

            "probability": round(probability * 100, 2),

            "risk": risk

        }

    @staticmethod
    def risk_level(probability):

        if probability < 0.30:
            return "Low"

        elif probability < 0.70:
            return "Medium"

        return "High"
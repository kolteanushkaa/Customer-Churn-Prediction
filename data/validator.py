import pandas as pd


class DataValidator:

    REQUIRED_COLUMNS = [
        "gender",
        "SeniorCitizen",
        "Partner",
        "Dependents",
        "tenure",
        "PhoneService",
        "InternetService",
        "Contract",
        "PaymentMethod",
        "MonthlyCharges",
        "TotalCharges",
        "Churn"
    ]

    @staticmethod
    def validate(df):

        if df.empty:
            return False, "Dataset is empty."

        missing = [
            col
            for col in DataValidator.REQUIRED_COLUMNS
            if col not in df.columns
        ]

        if missing:
            return False, f"Missing Columns: {missing}"

        return True, "Dataset is valid."
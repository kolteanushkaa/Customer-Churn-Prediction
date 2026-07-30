import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from imblearn.over_sampling import SMOTE


class DataPreprocessor:

    def __init__(self, df):

        self.df = df.copy()
        self.encoders = {}

    def preprocess(self):

        # -----------------------------
        # Remove Customer ID
        # -----------------------------
        if "customerID" in self.df.columns:
            self.df.drop(columns=["customerID"], inplace=True)

        # -----------------------------
        # Convert TotalCharges
        # -----------------------------
        if "TotalCharges" in self.df.columns:
            self.df["TotalCharges"] = pd.to_numeric(
                self.df["TotalCharges"],
                errors="coerce"
            )

        # -----------------------------
        # Identify column types
        # -----------------------------
        numeric_cols = self.df.select_dtypes(include=["number"]).columns
        categorical_cols = self.df.select_dtypes(
            include=["object", "string", "category"]
        ).columns

        # -----------------------------
        # Fill missing numeric values
        # -----------------------------
        for col in numeric_cols:
            self.df[col] = self.df[col].fillna(
                self.df[col].median()
            )

        # -----------------------------
        # Fill missing categorical values
        # -----------------------------
        for col in categorical_cols:
            self.df[col] = self.df[col].fillna(
                self.df[col].mode()[0]
            )

        # -----------------------------
        # Label Encode categorical columns
        # -----------------------------
        for col in categorical_cols:

            encoder = LabelEncoder()

            self.df[col] = encoder.fit_transform(
                self.df[col].astype(str)
            )

            self.encoders[col] = encoder

        # -----------------------------
        # Features & Target
        # -----------------------------
        X = self.df.drop(columns=["Churn"])
        y = self.df["Churn"]

        return X, y

    def train_test_data(self):

        X, y = self.preprocess()

        return train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=42,
            stratify=y
        )

    def apply_smote(self):

        X_train, X_test, y_train, y_test = self.train_test_data()

        smote = SMOTE(random_state=42)

        X_train_smote, y_train_smote = smote.fit_resample(
            X_train,
            y_train
        )

        return (
            X_train_smote,
            X_test,
            y_train_smote,
            y_test
        )
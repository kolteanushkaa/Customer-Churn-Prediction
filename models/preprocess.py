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

            self.df.drop(
                columns=["customerID"],
                inplace=True
            )

        # -----------------------------
        # Handle TotalCharges
        # -----------------------------

        if "TotalCharges" in self.df.columns:

            self.df["TotalCharges"] = pd.to_numeric(
                self.df["TotalCharges"],
                errors="coerce"
            )

            self.df["TotalCharges"].fillna(
                self.df["TotalCharges"].median(),
                inplace=True
            )

        # -----------------------------
        # Missing Values
        # -----------------------------

        for column in self.df.columns:

            if self.df[column].dtype == "object":

                self.df[column].fillna(
                    self.df[column].mode()[0],
                    inplace=True
                )

            else:

                self.df[column].fillna(
                    self.df[column].median(),
                    inplace=True
                )

        # -----------------------------
        # Label Encoding
        # -----------------------------

        categorical = self.df.select_dtypes(
            include="object"
        ).columns

        for column in categorical:

            encoder = LabelEncoder()

            self.df[column] = encoder.fit_transform(
                self.df[column]
            )

            self.encoders[column] = encoder

        # -----------------------------
        # Features and Target
        # -----------------------------

        X = self.df.drop(
            columns=["Churn"]
        )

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

        smote = SMOTE(
            random_state=42
        )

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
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
    # Handle Missing Values
    # -----------------------------
    numeric_cols = self.df.select_dtypes(include=["number"]).columns
    categorical_cols = self.df.select_dtypes(
        include=["object", "string", "category"]
    ).columns

    for col in numeric_cols:
        self.df[col] = self.df[col].fillna(
            self.df[col].median()
        )

    for col in categorical_cols:
        self.df[col] = self.df[col].fillna(
            self.df[col].mode()[0]
        )

    # -----------------------------
    # Label Encoding
    # -----------------------------
    categorical = self.df.select_dtypes(
        include=["object", "string", "category"]
    ).columns

    for column in categorical:

        encoder = LabelEncoder()

        self.df[column] = encoder.fit_transform(
            self.df[column].astype(str)
        )

        self.encoders[column] = encoder

    # -----------------------------
    # Features and Target
    # -----------------------------
    X = self.df.drop(columns=["Churn"])
    y = self.df["Churn"]

    return X, y
import streamlit as st
import plotly.express as px
import os
import pandas as pd
from data.loader import load_dataset
from data.validator import DataValidator
from analytics.profiler import DataProfiler
from analytics.dashboard import Dashboard
from models.preprocess import DataPreprocessor
from models.train import ModelTrainer
from analytics.evaluation import ModelEvaluation
from models.predictor import ChurnPredictor
from analytics.recommendations import RecommendationEngine
from analytics.feature_importance import FeatureImportance

st.set_page_config(
    page_title="Customer Churn Prediction",
    layout="wide"
)

st.title("📊 Customer Churn Prediction")

df = load_dataset("data/customer_churn.csv")

valid, message = DataValidator.validate(df)

if not valid:

    st.error(message)

    st.stop()

st.success(message)

profile = DataProfiler(df).generate_profile()

st.header("Dataset Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Rows", profile["rows"])

c2.metric("Columns", profile["columns"])

c3.metric("Missing", profile["missing_values"])

c4.metric("Duplicates", profile["duplicates"])

st.subheader("Dataset Preview")

st.dataframe(
    df.head(),
    use_container_width=True
)

left, right = st.columns(2)

with left:

    st.subheader("Numeric Columns")

    st.write(profile["numeric_columns"])

with right:

    st.subheader("Categorical Columns")

    st.write(profile["categorical_columns"])
    
    st.subheader("Column Data Types")
    dtype_df = (
        df.dtypes
        .reset_index()
        )
    dtype_df.columns = [
        "Column",
        "Data Type"
        ]
    st.dataframe(
        dtype_df,
        use_container_width=True
        )
st.header("📊 Exploratory Data Analysis")

dashboard = Dashboard(df)

dashboard.show()

preprocessor = DataPreprocessor(df)
X_train_smote, X_test, y_train_smote, y_test = preprocessor.apply_smote()
st.subheader("Before SMOTE")
st.bar_chart(y_train_smote.value_counts())

st.subheader("After SMOTE")
st.bar_chart(y_train_smote.value_counts())

st.header("⚙ Data Preprocessing")

c1, c2 = st.columns(2)

with c1:

    st.metric(
        "Training Samples",
        X_train_smote.shape[0]
    )

    st.metric(
        "Training Features",
        X_train_smote.shape[1]
    )

with c2:

    st.metric(
        "Testing Samples",
        X_test.shape[0]
    )

    st.metric(
        "Testing Features",
        X_test.shape[1]
    )

st.subheader("Processed Dataset")

st.write("Training Shape :", X_train_smote.shape)

st.write("Testing Shape :", X_test.shape)

st.write("Target Classes")

st.write(y_train_smote.value_counts())

st.subheader("Processed Dataset")

st.write("Training Shape :", X_train_smote.shape)

st.write("Testing Shape :", X_test.shape)

st.write("Target Classes")

st.write(y_train_smote.value_counts())

trainer = ModelTrainer(

    X_train_smote,

    X_test,

    y_train_smote,

    y_test
)
results, model = trainer.train_all_models()
st.header("🤖 Model Comparison")

st.dataframe(

    results,

    use_container_width=True
)

best = results.sort_values(

    "ROC AUC",

    ascending=False

).iloc[0]

st.success(

    f"""
Best Model

{best['Model']}

ROC AUC : {best['ROC AUC']}

Accuracy : {best['Accuracy']}
"""
)



fig = px.bar(

    results,

    x="Model",

    y="ROC AUC",

    color="Model",

    text="ROC AUC",

    title="Model Comparison"
)

st.plotly_chart(

    fig,

    use_container_width=True
)


if os.path.exists("models/churn_model.pkl"):

    st.success("Model Saved Successfully")
    
evaluation = ModelEvaluation(

    model,

    X_test,

    y_test
)

st.header("📈 Model Evaluation")

metrics = evaluation.metrics()

c1, c2, c3, c4, c5 = st.columns(5)

c1.metric("Accuracy", metrics["Accuracy"])

c2.metric("Precision", metrics["Precision"])

c3.metric("Recall", metrics["Recall"])

c4.metric("F1 Score", metrics["F1 Score"])

c5.metric("ROC AUC", metrics["ROC AUC"])

st.subheader("Confusion Matrix")

cm = evaluation.confusion()

st.dataframe(

    cm,

    use_container_width=True
)

st.subheader("Classification Report")

report = evaluation.report()

report_df = pd.DataFrame(report).transpose()

st.dataframe(

    report_df,

    use_container_width=True
)

st.subheader("ROC Curve")

st.plotly_chart(

    evaluation.roc_curve(),

    use_container_width=True
)

st.subheader("Precision Recall Curve")

st.plotly_chart(

    evaluation.precision_recall_curve(),

    use_container_width=True
)
st.header("🎯 Customer Churn Prediction")
with st.form("prediction_form"):

    gender = st.selectbox("Gender", [0, 1])

    senior = st.selectbox("Senior Citizen", [0, 1])

    partner = st.selectbox("Partner", [0, 1])

    dependents = st.selectbox("Dependents", [0, 1])

    tenure = st.slider("Tenure", 0, 72, 12)

    phone = st.selectbox("Phone Service", [0, 1])

    multiple = st.selectbox("Multiple Lines", [0, 1, 2])

    internet = st.selectbox("Internet Service", [0, 1, 2])

    online_security = st.selectbox("Online Security", [0, 1, 2])

    online_backup = st.selectbox("Online Backup", [0, 1, 2])

    device = st.selectbox("Device Protection", [0, 1, 2])

    tech_support = st.selectbox("Tech Support", [0, 1, 2])

    streaming_tv = st.selectbox("Streaming TV", [0, 1, 2])

    streaming_movies = st.selectbox("Streaming Movies", [0, 1, 2])

    contract = st.selectbox("Contract", [0, 1, 2])

    paperless = st.selectbox("Paperless Billing", [0, 1])

    payment = st.selectbox("Payment Method", [0, 1, 2, 3])

    monthly = st.number_input(
        "Monthly Charges",
        min_value=0.0,
        max_value=200.0,
        value=75.0
    )

    total = st.number_input(
        "Total Charges",
        min_value=0.0,
        max_value=10000.0,
        value=1200.0
    )

    submitted = st.form_submit_button("Predict")

if submitted:

    customer = {
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple,
        "InternetService": internet,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total
    }

    predictor = ChurnPredictor()

    result = predictor.predict(customer)

    st.subheader("Prediction Result")

    if result["prediction"] == 1:
        st.error("Customer is likely to Churn")
    else:
        st.success("Customer is likely to Stay")

    c1, c2 = st.columns(2)

    c1.metric(
        "Churn Probability",
        f"{result['probability']} %"
    )

    c2.metric(
        "Risk Level",
        result["risk"]
    )

    st.subheader("Business Recommendations")

    recommendations = RecommendationEngine.generate(customer)

    for recommendation in recommendations:
        st.success(recommendation)

    importance = FeatureImportance(
        predictor.model,
        X_train_smote.columns
    )

    importance_df = importance.get_importance()

    fig = px.bar(
        importance_df.head(10),
        x="Importance",
        y="Feature",
        orientation="h",
        title="Top 10 Important Features"
    )

    st.plotly_chart(fig, use_container_width=True)
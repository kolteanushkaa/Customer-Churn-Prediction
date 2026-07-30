import joblib
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from xgboost import XGBClassifier


class ModelTrainer:

    def __init__(self,
                 X_train,
                 X_test,
                 y_train,
                 y_test):

        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test

    def train_all_models(self):

        models = {

            "Logistic Regression":
                LogisticRegression(max_iter=1000),

            "Decision Tree":
                DecisionTreeClassifier(random_state=42),

            "Random Forest":
                RandomForestClassifier(
                    n_estimators=200,
                    random_state=42
                ),

            "XGBoost":
                XGBClassifier(
                    random_state=42,
                    eval_metric="logloss"
                )
        }

        results = []

        best_model = None
        best_auc = 0

        for name, model in models.items():

            model.fit(
                self.X_train,
                self.y_train
            )

            prediction = model.predict(
                self.X_test
            )

            probability = model.predict_proba(
                self.X_test
            )[:,1]

            accuracy = accuracy_score(
                self.y_test,
                prediction
            )

            precision = precision_score(
                self.y_test,
                prediction
            )

            recall = recall_score(
                self.y_test,
                prediction
            )

            f1 = f1_score(
                self.y_test,
                prediction
            )

            auc = roc_auc_score(
                self.y_test,
                probability
            )

            results.append({

                "Model":name,

                "Accuracy":round(accuracy,4),

                "Precision":round(precision,4),

                "Recall":round(recall,4),

                "F1 Score":round(f1,4),

                "ROC AUC":round(auc,4)

            })

            if auc > best_auc:

                best_auc = auc

                best_model = model

        result_df = pd.DataFrame(results)

        joblib.dump(
            best_model,
            "models/churn_model.pkl"
        )

        return result_df, best_model
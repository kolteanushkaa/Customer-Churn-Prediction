import pandas as pd
import plotly.express as px

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve
)


class ModelEvaluation:

    def __init__(self, model, X_test, y_test):

        self.model = model
        self.X_test = X_test
        self.y_test = y_test

        self.y_pred = model.predict(X_test)
        self.y_prob = model.predict_proba(X_test)[:, 1]

    def metrics(self):

        return {

            "Accuracy":
                round(
                    accuracy_score(
                        self.y_test,
                        self.y_pred
                    ),
                    4
                ),

            "Precision":
                round(
                    precision_score(
                        self.y_test,
                        self.y_pred
                    ),
                    4
                ),

            "Recall":
                round(
                    recall_score(
                        self.y_test,
                        self.y_pred
                    ),
                    4
                ),

            "F1 Score":
                round(
                    f1_score(
                        self.y_test,
                        self.y_pred
                    ),
                    4
                ),

            "ROC AUC":
                round(
                    roc_auc_score(
                        self.y_test,
                        self.y_prob
                    ),
                    4
                )
        }

    def confusion(self):

        cm = confusion_matrix(
            self.y_test,
            self.y_pred
        )

        return pd.DataFrame(

            cm,

            index=["Actual No", "Actual Yes"],

            columns=["Predicted No", "Predicted Yes"]
        )

    def report(self):

        return classification_report(

            self.y_test,

            self.y_pred,

            output_dict=True
        )

    def roc_curve(self):

        fpr, tpr, _ = roc_curve(
            self.y_test,
            self.y_prob
        )

        fig = px.area(

            x=fpr,

            y=tpr,

            title="ROC Curve",

            labels={
                "x": "False Positive Rate",
                "y": "True Positive Rate"
            }
        )

        fig.add_shape(
            type="line",
            x0=0,
            y0=0,
            x1=1,
            y1=1
        )

        return fig

    def precision_recall_curve(self):

        precision, recall, _ = precision_recall_curve(

            self.y_test,

            self.y_prob
        )

        fig = px.line(

            x=recall,

            y=precision,

            title="Precision Recall Curve",

            labels={
                "x": "Recall",
                "y": "Precision"
            }
        )

        return fig
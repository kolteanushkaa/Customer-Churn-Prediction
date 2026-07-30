import pandas as pd


class FeatureImportance:

    def __init__(self, model, feature_names):

        self.model = model
        self.feature_names = feature_names

    def get_importance(self):

        importance = pd.DataFrame({

            "Feature": self.feature_names,

            "Importance": self.model.feature_importances_

        })

        importance = importance.sort_values(

            by="Importance",

            ascending=False

        )

        return importance
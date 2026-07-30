import pandas as pd


class DataProfiler:

    def __init__(self, df):
        self.df = df

    def generate_profile(self):

        return {

            "rows": self.df.shape[0],

            "columns": self.df.shape[1],

            "missing_values": self.df.isnull().sum().sum(),

            "duplicates": self.df.duplicated().sum(),

            "memory_usage": round(
                self.df.memory_usage(deep=True).sum() / 1024,
                2
            ),

            "numeric_columns":

                self.df.select_dtypes(
                    include="number"
                ).columns.tolist(),

            "categorical_columns":

                self.df.select_dtypes(
                    exclude="number"
                ).columns.tolist(),

            "column_types":

                self.df.dtypes.astype(str).to_dict()
        }
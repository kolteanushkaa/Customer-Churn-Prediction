import pandas as pd


def load_dataset(file_path):
    """
    Load customer churn dataset.
    """

    try:
        df = pd.read_csv(file_path)
        return df

    except Exception as e:
        raise Exception(f"Unable to load dataset.\n{e}")
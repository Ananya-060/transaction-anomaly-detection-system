import numpy as np


def create_features(df):
    df = df.copy()

    df["hour_of_day"] = (df["Time"] // 3600) % 24
    df["is_night_transaction"] = df["hour_of_day"].apply(
        lambda x: 1 if 0 <= x <= 5 else 0
    )
    df["log_amount"] = np.log1p(df["Amount"])
    df["amount_zscore"] = (
        (df["Amount"] - df["Amount"].mean()) / df["Amount"].std()
    )

    return df

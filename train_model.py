import pandas as pd
import os
from src.features import create_features
from src.model import train_isolation_forest, save_model


def main():
    data_path = "data/creditcard.csv"
    if not os.path.exists(data_path):
        print(f"Error: {data_path} not found.")
        return

    print("Loading data...")
    df = pd.read_csv(data_path)

    print("Creating features...")
    df = create_features(df)

    print("Preparing data for training...")
    X = df.drop("Class", axis=1, errors="ignore")

    X = X.select_dtypes(include=['number'])

    print("Training Isolation Forest...")
    model, scaler = train_isolation_forest(X)

    print("Saving models to src/...")
    save_model(model, scaler)
    print("Training complete.")


if __name__ == "__main__":
    main()

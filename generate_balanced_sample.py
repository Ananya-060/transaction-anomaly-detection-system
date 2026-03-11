import pandas as pd
import os


def create_balanced_sample():
    data_path = "data/creditcard.csv"
    output_path = "data/sample_transactions.csv"

    if not os.path.exists(data_path):
        print(f"Error: {data_path} not found.")
        return

    print("Loading original dataset...")
    df = pd.read_csv(data_path)

    print("Creating balanced sample...")
    fraud = df[df['Class'] == 1].head(50)
    normal = df[df['Class'] == 0].head(450)

    sample = pd.concat([fraud, normal]).sample(frac=1, random_state=42)

    print(f"Saving balanced sample to {output_path}...")
    sample.to_csv(output_path, index=False)
    print("Done!")


if __name__ == "__main__":
    create_balanced_sample()

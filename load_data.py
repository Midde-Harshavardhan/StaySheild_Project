import os
import pandas as pd

DATA_PATH = r"C:\Users\likhi\OneDrive\Desktop\ML_Project\hotel_bookings.csv.zip"


def load_data(path=DATA_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found at: {path}")

    return pd.read_csv(path, compression="zip")


def get_data_summary(df):
    return {
        "n_rows": df.shape[0],
        "n_columns": df.shape[1],
        "columns": list(df.columns),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing_values": df.isnull().sum().to_dict(),
        "preview": df.head().to_dict("records")
    }


if __name__ == "__main__":
    data = load_data()
    print(get_data_summary(data))
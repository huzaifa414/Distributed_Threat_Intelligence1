import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# -------------------------
# Load Dataset
# -------------------------

def load_dataset():

    data = pd.read_csv("data/CICIDS2017.csv").sample(10000, random_state=42)

    data.columns = data.columns.str.strip()

    return data


# -------------------------
# Missing Values
# -------------------------

def check_missing(data):

    return data.isnull().sum()


# -------------------------
# Data Preprocessing
# -------------------------

def preprocess_data(data):

    # Remove missing values
    data = data.dropna()

    # Remove duplicate rows
    data = data.drop_duplicates()

    # Remove leading/trailing spaces from column names
    data.columns = data.columns.str.strip()

    # Convert Attack Type into binary labels
    # BENIGN = Normal (0)
    # All other attacks = Threat (1)

    data["Attack Type"] = data["Attack Type"].astype(str).str.strip()

    data["Attack Type"] = data["Attack Type"].apply(
        lambda x: 0 if x.upper() == "BENIGN" else 1
    )

   #No scaling required for Random Forest

    return data


# -------------------------
# Feature Extraction
# -------------------------

def feature_extraction(data):

    X = data.drop("Attack Type", axis=1)

    y = data["Attack Type"]

    return X, y
import streamlit as st
import pandas as pd

from src.feature_extractor import (
    load_dataset,
    check_missing,
    preprocess_data,
    feature_extraction
)

from src.detector import (
    train_detection_model,
    detect_anomaly
)

# -------------------------------------------------
# Page Configuration
# -------------------------------------------------

st.set_page_config(
    page_title="Threat Intelligence Dashboard",
    layout="wide"
)

st.title("🛡 Distributed Threat Intelligence and Real-Time Anomaly Detection Platform")

# -------------------------------------------------
# Step 1 : Load Dataset
# -------------------------------------------------

data = load_dataset()

st.write(data.columns)

st.header("Step 1 : Load Dataset")

st.write("Dataset Shape :", data.shape)

st.dataframe(data.head())

# -------------------------------------------------
# Step 2 : Missing Value Analysis
# -------------------------------------------------

st.header("Step 2 : Missing Value Analysis")

missing = check_missing(data)

st.dataframe(missing)

# -------------------------------------------------
# Step 3 : Data Preprocessing
# -------------------------------------------------

processed_data = preprocess_data(data)

st.header("Step 3 : Data Preprocessing")

st.write("Processed Dataset Shape :", processed_data.shape)

st.dataframe(processed_data.head())

# -------------------------------------------------
# Step 4 : Dataset Statistics
# -------------------------------------------------

st.header("Step 4 : Dataset Statistics")

st.dataframe(processed_data.describe())

# -------------------------------------------------
# Step 5 : Feature Extraction
# -------------------------------------------------

X, y = feature_extraction(processed_data)

st.header("Step 5 : Feature Extraction")

st.write("Feature Matrix Shape :", X.shape)

st.write("Target Shape :", y.shape)

# -------------------------------------------------
# Step 6 : Detection Layer
# -------------------------------------------------

st.header("Step 6 : Detection Layer")

if st.button("Run Anomaly Detection"):

    model, X_test, y_test = train_detection_model(X, y)

    result, accuracy = detect_anomaly(model, X_test, y_test)

    st.success("Detection Completed Successfully")

    st.metric(
        label="Detection Accuracy",
        value=f"{accuracy*100:.2f}%"
    )

    if result == "Normal":
        st.success("Traffic Status : NORMAL")
    else:
        st.error("Traffic Status : THREAT")
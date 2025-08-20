import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

# -------------------------------
# Streamlit App
# -------------------------------
st.set_page_config(page_title="🚗 Predictive Maintenance App", layout="wide")

st.title("🚗 Predictive Maintenance - Risk Prediction")
st.write("Upload your dataset, train a model, and predict equipment breakdown risk.")

# File Upload
uploaded_file = st.file_uploader("📂 Upload your processed dataset (CSV)", type=["csv"])

if uploaded_file is not None:
    # Load dataset
    df = pd.read_csv(uploaded_file)
    st.subheader("📊 Dataset Preview")
    st.write(df.head())

    # Target column selection
    target_col = st.selectbox("🎯 Select target column (e.g., maintenance_required)", df.columns)

    if target_col:
        # Features and Target
        X = df.drop(columns=[target_col])
        y = df[target_col]

        # Handle categorical columns
        X = pd.get_dummies(X)

        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # Train Model
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)

        # Evaluate
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        st.success(f"✅ Model trained with accuracy: {acc:.2f}")

        # Feature Importance
        st.subheader("📌 Feature Importance")
        importances = model.feature_importances_
        feat_importance = pd.Series(importances, index=X.columns).sort_values(ascending=False)

        fig, ax = plt.subplots()
        feat_importance.head(10).plot(kind="bar", ax=ax)
        plt.title("Top 10 Important Features")
        st.pyplot(fig)

        # Prediction Section
        st.subheader("🔮 Predict Breakdown Risk")

        # User input for prediction
        input_data = {}
        for col in X.columns:
            val = st.number_input(f"Enter value for {col}", value=float(X[col].mean()))
            input_data[col] = val

        if st.button("Predict Risk"):
            input_df = pd.DataFrame([input_data])
            prediction = model.predict(input_df)[0]
            prob = model.predict_proba(input_df)[0][1]

            if prediction == 1:
                st.error(f"⚠️ High Risk of Breakdown (Probability: {prob:.2f})")
            else:
                st.success(f"✅ No Breakdown Predicted (Probability: {prob:.2f})")

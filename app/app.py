
# app.py — CardioAI Screening Dashboard
# Run with: streamlit run app.py

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib, json, shap

# ─── Load assets ───
model       = joblib.load('model.pkl')
scaler      = joblib.load('scaler.pkl')
feat_cols   = json.load(open('feature_cols.json'))
sample_pt   = json.load(open('sample_patient.json'))

# ─── Feature metadata ───
continuous_cols = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak', 'ca']
categorical_cols = ['cp', 'restecg', 'slope', 'thal']
binary_cols = ['sex', 'fbs', 'exang']

st.set_page_config(page_title="CardioAI — Heart Disease Screening", layout="wide")
st.title("🫀 CardioAI — Heart Disease Risk Screening")
st.markdown("*Decision-support tool for community hospital cardiologists.*")
st.markdown("---")

# ─── E1: Input Form ───
st.subheader("Patient Clinical Data")
st.caption("Form pre-populated with a real test patient. Adjust values as needed.")

col1, col2, col3 = st.columns(3)
with col1:
    age      = st.number_input("Age (20–80)",      min_value=20, max_value=80,  value=int(sample_pt.get('age', 55)))
    trestbps = st.number_input("Resting BP (80–200 mmHg)", min_value=80, max_value=200, value=int(sample_pt.get('trestbps', 130)))
    chol     = st.number_input("Cholesterol (100–600 mg/dl)", min_value=100, max_value=600, value=int(sample_pt.get('chol', 250)))
    sex      = st.selectbox("Sex (0=Female, 1=Male)", [0, 1], index=int(sample_pt.get('sex', 1)))
    fbs      = st.selectbox("Fasting Blood Sugar > 120 mg/dl (0=No, 1=Yes)", [0, 1], index=int(sample_pt.get('fbs', 0)))
with col2:
    thalach  = st.number_input("Max Heart Rate (70–210 bpm)", min_value=70, max_value=210, value=int(sample_pt.get('thalach', 150)))
    oldpeak  = st.number_input("ST Depression (0.0–6.2)", min_value=0.0, max_value=6.2, value=float(sample_pt.get('oldpeak', 1.0)), step=0.1)
    ca       = st.number_input("Major Vessels (0–3)", min_value=0, max_value=3, value=int(sample_pt.get('ca', 0)))
    exang    = st.selectbox("Exercise-Induced Angina (0=No, 1=Yes)", [0, 1], index=int(sample_pt.get('exang', 0)))
with col3:
    cp       = st.selectbox("Chest Pain Type (0=Typical, 1=Atypical, 2=Non-Anginal, 3=Asymptomatic)",
                            [0, 1, 2, 3], index=int(sample_pt.get('cp', 0)))
    restecg  = st.selectbox("Resting ECG (0=Normal, 1=ST-T Abnormal, 2=LV Hypertrophy)",
                            [0, 1, 2], index=int(sample_pt.get('restecg', 0)))
    slope    = st.selectbox("ST Slope (0=Upsloping, 1=Flat, 2=Downsloping)",
                            [0, 1, 2], index=int(sample_pt.get('slope', 1)))
    thal     = st.selectbox("Thalassemia (1=Normal, 2=Fixed Defect, 3=Reversible Defect)",
                            [1, 2, 3], index=int(sample_pt.get('thal', 2)) - 1)

# ─── Build input dict and one-hot encode ───
def preprocess_input(age, sex, cp, trestbps, chol, fbs, restecg,
                     thalach, exang, oldpeak, slope, ca, thal):
    raw = pd.DataFrame([{
        'age': age, 'sex': sex, 'cp': cp, 'trestbps': trestbps,
        'chol': chol, 'fbs': fbs, 'restecg': restecg, 'thalach': thalach,
        'exang': exang, 'oldpeak': oldpeak, 'slope': slope, 'ca': ca, 'thal': thal
    }])
    encoded = pd.get_dummies(raw, columns=['cp','restecg','slope','thal'], drop_first=False)
    encoded[continuous_cols] = scaler.transform(encoded[continuous_cols])
    # Align columns to training features
    for col in feat_cols:
        if col not in encoded.columns:
            encoded[col] = 0
    encoded = encoded[feat_cols]
    return encoded

# ─── E2: Predict Button and Results Panel ───
st.markdown("---")
if st.button("🔍 Predict", use_container_width=True):
    X_input = preprocess_input(age, sex, cp, trestbps, chol, fbs,
                               restecg, thalach, exang, oldpeak, slope, ca, thal)
    prediction = model.predict(X_input)[0]
    confidence = model.predict_proba(X_input)[0][prediction] * 100

    st.subheader("Prediction Result")
    if prediction == 1:
        st.error(f"🔴 **DISEASE PRESENT** — Confidence: {confidence:.1f}%")
    else:
        st.success(f"🟢 **NO DISEASE DETECTED** — Confidence: {confidence:.1f}%")

    # ─── SHAP: top 3 features ───
    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(X_input)
    shap_series = pd.Series(shap_vals[0], index=feat_cols).abs().sort_values(ascending=False)
    top3 = shap_series.head(3)

    st.subheader("Top 3 Features Driving This Prediction")
    fig, ax = plt.subplots(figsize=(6, 2.5))
    top3.sort_values().plot(kind='barh', ax=ax, color='steelblue')
    ax.set_xlabel('|SHAP Value|')
    ax.set_title('Feature Importance for This Patient')
    st.pyplot(fig)

    # ─── Plain-English Explanation ───
    top1 = top3.index[0].replace('_', ' ')
    top2_feat = top3.index[1].replace('_', ' ')
    risk_word = "elevated cardiac risk" if prediction == 1 else "lower cardiac risk"
    st.info(
        f"This patient's strongest predictive signals are **{top1}** and **{top2_feat}**. "
        f"Together these features indicate {risk_word} according to the model. "
        f"A cardiologist should review these findings alongside the full clinical history "
        f"before making any treatment decision."
    )


import streamlit as st
import pandas as pd
from pycaret.regression import load_model, predict_model

st.set_page_config(page_title="Student Final Grade Predictor", layout="centered")
st.title("Student Final Grade (G3) Predictor")

model = load_model("student_grade_model")

g1 = st.number_input("G1 (0-20)", min_value=0, max_value=20, value=10, step=1)
g2 = st.number_input("G2 (0-20)", min_value=0, max_value=20, value=10, step=1)
studytime = st.number_input("studytime (1-4)", min_value=1, max_value=4, value=2, step=1)
failures = st.number_input("failures", min_value=0, max_value=10, value=0, step=1)
absences = st.number_input("absences", min_value=0, max_value=200, value=0, step=1)
dalc = st.number_input("Dalc (1-5)", min_value=1, max_value=5, value=1, step=1)
walc = st.number_input("Walc (1-5)", min_value=1, max_value=5, value=1, step=1)
goout = st.number_input("goout (1-5)", min_value=1, max_value=5, value=3, step=1)
freetime = st.number_input("freetime (1-5)", min_value=1, max_value=5, value=3, step=1)

alc_avg = (dalc + walc) / 2.0
study_abs_ratio = studytime / (1.0 + absences)
fail_ind = 1 if failures > 0 else 0

row = pd.DataFrame({
    "G1":[g1],
    "G2":[g2],
    "studytime":[studytime],
    "failures":[failures],
    "absences":[absences],
    "Dalc":[dalc],
    "Walc":[walc],
    "goout":[goout],
    "freetime":[freetime],
    "alc_avg":[alc_avg],
    "study_abs_ratio":[study_abs_ratio],
    "fail_ind":[fail_ind]
})

if st.button("Predict Final Grade (G3)"):
    preds = predict_model(model, data=row)
    yhat = preds["prediction_label"].iloc[0] if "prediction_label" in preds.columns else preds["Label"].iloc[0]
    st.metric("Predicted G3", f"{float(yhat):.2f}")

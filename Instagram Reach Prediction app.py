
import streamlit as st
import pandas as pd
from pycaret.regression import load_model, predict_model

st.set_page_config(page_title="Instagram Reach Predictor", layout="centered")
st.title("Instagram Reach Predictor")

model = load_model("ig_reach_model")

likes = st.number_input("Likes", min_value=0, value=0, step=1)
saves = st.number_input("Saves", min_value=0, value=0, step=1)
comments = st.number_input("Comments", min_value=0, value=0, step=1)
shares = st.number_input("Shares", min_value=0, value=0, step=1)
profile_visits = st.number_input("Profile Visits", min_value=0, value=0, step=1)
follows = st.number_input("Follows", min_value=0, value=0, step=1)

if st.button("Predict Impressions"):
    row = pd.DataFrame({
        "Likes":[likes],
        "Saves":[saves],
        "Comments":[comments],
        "Shares":[shares],
        "Profile Visits":[profile_visits],
        "Follows":[follows]
    })
    preds = predict_model(model, data=row)
    yhat = preds["prediction_label"].iloc[0] if "prediction_label" in preds.columns else preds["Label"].iloc[0]
    st.metric("Predicted Impressions", f"{int(round(float(yhat))):,}")

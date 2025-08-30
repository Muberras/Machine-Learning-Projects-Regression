
import streamlit as st
import pandas as pd
from pycaret.regression import load_model, predict_model

st.set_page_config(page_title="Diamond Price Predictor", layout="centered")
st.title("Diamond Price Predictor")

model = load_model("diamond_price_model")

carat = st.number_input("carat", min_value=0.0, value=0.30, step=0.01, format="%.2f")
cut = st.selectbox("cut", ["Fair","Good","Very Good","Premium","Ideal"])
color = st.selectbox("color", ["J","I","H","G","F","E","D"])
clarity = st.selectbox("clarity", ["I1","SI2","SI1","VS2","VS1","VVS2","VVS1","IF"])
depth = st.number_input("depth", min_value=40.0, max_value=80.0, value=61.5, step=0.1, format="%.1f")
table = st.number_input("table", min_value=40.0, max_value=100.0, value=57.0, step=0.1, format="%.1f")
x = st.number_input("x", min_value=0.0, value=4.0, step=0.01, format="%.2f")
y = st.number_input("y", min_value=0.0, value=4.0, step=0.01, format="%.2f")
z = st.number_input("z", min_value=0.0, value=2.5, step=0.01, format="%.2f")

size = x * y * z

row = pd.DataFrame({
    "carat":[carat],
    "depth":[depth],
    "table":[table],
    "size":[size],
    "cut":[cut],
    "color":[color],
    "clarity":[clarity]
})

if st.button("Predict price"):
    preds = predict_model(model, data=row)
    yhat = preds["prediction_label"].iloc[0] if "prediction_label" in preds.columns else preds["Label"].iloc[0]
    st.metric("Predicted price (USD)", f"{int(round(float(yhat))):,}")

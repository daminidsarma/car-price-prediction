import pickle
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Car Price Predictor", page_icon="🚗", layout="centered")

# ---------- Cached loaders ----------
@st.cache_resource
def load_model(path: str = "LinearRegressionModel.pkl"):
    with open(path, "rb") as f:
        return pickle.load(f)

@st.cache_data
def load_data(path: str = "Cleaned_Car_data.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    # Expecting columns: company, name, year, fuel_type, kms_driven
    # Light normalization for robustness
    if "km_driven" in df.columns and "kms_driven" not in df.columns:
        df = df.rename(columns={"km_driven": "kms_driven"})
    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
    if "kms_driven" in df.columns:
        df["kms_driven"] = pd.to_numeric(df["kms_driven"], errors="coerce").fillna(0).astype(int)
    return df.dropna(subset=["company", "name", "year", "fuel_type"])

model = load_model("LinearRegressionModel.pkl")
car = load_data("Cleaned_Car_data.csv")

st.title("🚗 Car Price Predictor")
st.caption("Enter car details to estimate the resale price.")

# ---------- UI ----------
companies = ["Select Company"] + sorted(car["company"].astype(str).unique().tolist())
company = st.selectbox("Car Company", companies, index=0)

# Filter models by company if chosen
if company != "Select Company":
    models = sorted(car.loc[car["company"] == company, "name"].astype(str).unique().tolist())
else:
    models = sorted(car["name"].astype(str).unique().tolist())

car_model = st.selectbox("Car Model", models)

col1, col2, col3 = st.columns(3)
with col1:
    years = sorted(car["year"].dropna().astype(int).unique().tolist(), reverse=True)
    year = st.selectbox("Year of Purchase", years)
with col2:
    fuels = sorted(car["fuel_type"].astype(str).unique().tolist())
    fuel_type = st.selectbox("Fuel Type", fuels)
with col3:
    kms = st.number_input("Kilometres Driven", min_value=0, step=1000, value=50000)

# ---------- Predict ----------
if st.button("Predict Price"):
    # Model expects columns: ['name','company','year','kms_driven','fuel_type']
    input_df = pd.DataFrame(
        [{
            "name": car_model,
            "company": company,
            "year": int(year),
            "kms_driven": int(kms),
            "fuel_type": fuel_type
        }]
    )

    try:
        pred = float(model.predict(input_df)[0])
        st.success(f"Estimated Price: ₹{pred:,.2f}")
        st.caption("Note: Estimate based on a Linear Regression model trained on the Quikr dataset.")
    except Exception as e:
        st.error("Prediction failed. Ensure the pickled model was trained to accept raw categorical columns.")
        with st.expander("Show error details"):
            st.code(repr(e))

# ---------- (Optional) Peek at data ----------
with st.expander("Preview dataset"):
    st.write(car.head(10))

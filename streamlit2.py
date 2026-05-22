import streamlit as st
import pandas as pd
import joblib

# ======================
# LOAD MODEL
# ======================
data = joblib.load("pipeline.pkl")

model = data["model"]
scaler = data["scaler"]
columns = data["columns"]

# ======================
# PAGE SETTINGS
# ======================
st.set_page_config(page_title="Stock Prediction", layout="centered")

st.title("🛒 Retail Stock-Out Prediction")
st.write("Enter store details to predict stock-out")

# ======================
# INPUTS
# ======================
st.subheader("📊 Enter Details")

current_stock = st.number_input("Current Stock", min_value=0, max_value=500, value=50)
avg_daily_sales = st.number_input("Avg Daily Sales", min_value=0, max_value=100, value=10)
supplier_delay = st.number_input("Supplier Delay (days)", min_value=0, max_value=10, value=1)
store_traffic = st.number_input("Store Traffic", min_value=0, max_value=10, value=5)

price = st.number_input("Price", min_value=0.0, value=100.0)
discount_percent = st.number_input("Discount %", min_value=0.0, max_value=100.0, value=10.0)

restock_frequency = st.number_input("Restock Frequency", min_value=0, max_value=10, value=3)
warehouse_distance = st.number_input("Warehouse Distance", min_value=0.0, value=10.0)

promotion_active = st.selectbox("Promotion Active", [0, 1])

region = st.selectbox("Region", ["East","North","South","West","Central"])
day = st.selectbox("Day", ["Mon","Tue","Wed","Thu","Fri"])
category = st.selectbox("Category", ["Grocery","Home","Beauty","Electronics","Clothing","Toys"])
store_type = st.selectbox("Store Type", ["Warehouse","Supermarket","Local","Convenience","Mall"])

# ======================
# PREDICTION
# ======================
if st.button("🔍 Predict"):

    # Create input dictionary
    input_dict = {
        "current_stock": current_stock,
        "avg_daily_sales": avg_daily_sales,
        "supplier_delay": supplier_delay,
        "store_traffic": store_traffic,
        "price": price,
        "discount_percent": discount_percent,
        "restock_frequency": restock_frequency,
        "warehouse_distance": warehouse_distance,
        "promotion_active": promotion_active
    }

    input_df = pd.DataFrame([input_dict])

    # Add missing columns
    for col in columns:
        if col not in input_df.columns:
            input_df[col] = 0

    # One-hot encoding
    input_df[f"region_{region}"] = 1
    input_df[f"day_of_week_{day}"] = 1
    input_df[f"product_category_{category}"] = 1
    input_df[f"store_type_{store_type}"] = 1

    # Reorder columns
    input_df = input_df[columns]

    # Scaling
    if scaler is not None:
        input_df = pd.DataFrame(scaler.transform(input_df), columns=columns)

    # Prediction
    result = model.predict(input_df)[0]

    # ======================
    # OUTPUT
    # ======================
    st.subheader("📢 Prediction Result")

    if result == 1:
        st.error("⚠️ Stock-Out Likely!")
    else:
        st.success("✅ Stock Available")
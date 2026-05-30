import streamlit as st
import numpy as np
import joblib

# Page config
st.set_page_config(page_title="House Price Predictor", page_icon="🏠", layout="wide")

# Custom CSS
st.markdown("""
    <style>
    .stButton>button { background-color: #4CAF50; color: white; font-size: 18px; border-radius: 10px; padding: 10px 24px; }
    .stButton>button:hover { background-color: #45a049; }
    .prediction-box { background-color: #e8f4f8; padding: 20px; border-radius: 15px; text-align: center; margin-top: 20px; }
    h1 { color: #2c3e50; text-align: center; }
    </style>
""", unsafe_allow_html=True)

st.markdown("<h1>🏡 House Price Prediction App</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center;'>Enter house details below</p>", unsafe_allow_html=True)

# Load model
@st.cache_resource
def load_model():
    return joblib.load('house_price_model_simple.pkl')

model = load_model()

# Input fields (exactly 17 features in the same order as training)
col1, col2 = st.columns(2)

with col1:
    lot_area = st.number_input("Lot Area (sq ft)", min_value=500, max_value=200000, value=10000, step=500)
    gr_liv_area = st.number_input("Above Ground Living Area (sq ft)", min_value=300, max_value=6000, value=1500, step=50)
    total_bsmt_sf = st.number_input("Total Basement Area (sq ft)", min_value=0, max_value=5000, value=800, step=50)
    first_flr_sf = st.number_input("First Floor Area (sq ft)", min_value=300, max_value=5000, value=1000, step=50)
    second_flr_sf = st.number_input("Second Floor Area (sq ft)", min_value=0, max_value=3000, value=500, step=50)
    year_built = st.number_input("Year Built", min_value=1800, max_value=2025, value=2000, step=1)
    overall_qual = st.slider("Overall Quality (1-10)", 1, 10, 6)
    overall_cond = st.slider("Overall Condition (1-10)", 1, 10, 5)

with col2:
    kitchen_qual = st.selectbox("Kitchen Quality", ["Ex", "Gd", "TA", "Fa", "Po"])
    kitchen_map = {"Ex": 5, "Gd": 4, "TA": 3, "Fa": 2, "Po": 1}
    kitchen_qual_enc = kitchen_map[kitchen_qual]
    
    bsmt_qual = st.selectbox("Basement Quality", ["Ex", "Gd", "TA", "Fa", "Po", "None"])
    bsmt_map = {"Ex": 5, "Gd": 4, "TA": 3, "Fa": 2, "Po": 1, "None": 0}
    bsmt_qual_enc = bsmt_map[bsmt_qual]
    
    heating_qc = st.selectbox("Heating Quality", ["Ex", "Gd", "TA", "Fa", "Po"])
    heating_map = {"Ex": 5, "Gd": 4, "TA": 3, "Fa": 2, "Po": 1}
    heating_qc_enc = heating_map[heating_qc]
    
    fireplaces = st.slider("Fireplaces", 0, 3, 0)
    garage_cars = st.slider("Garage Capacity (cars)", 0, 4, 2)
    garage_area = st.number_input("Garage Area (sq ft)", min_value=0, max_value=1500, value=400, step=50)
    central_air = st.selectbox("Central Air", ["Yes", "No"])
    central_air_enc = 1 if central_air == "Yes" else 0
    bedrooms = st.slider("Bedrooms above grade", 0, 8, 3)
    full_bath = st.slider("Full Bathrooms", 0, 4, 2)

# Predict button
if st.button("🔮 Predict House Price"):
    # Apply same log transformations as training
    lot_area_log = np.log1p(lot_area)
    gr_liv_area_log = np.log1p(gr_liv_area)
    total_bsmt_sf_log = np.log1p(total_bsmt_sf)
    first_flr_sf_log = np.log1p(first_flr_sf)
    second_flr_sf_log = np.log1p(second_flr_sf)
    garage_area_log = np.log1p(garage_area)
    
    # Create feature array in EXACT order
    features = np.array([[
        lot_area_log, gr_liv_area_log, total_bsmt_sf_log, first_flr_sf_log, second_flr_sf_log,
        year_built, overall_qual, overall_cond, kitchen_qual_enc,
        bsmt_qual_enc, heating_qc_enc, fireplaces,
        garage_cars, garage_area_log, central_air_enc, bedrooms, full_bath
    ]])
    
    # Predict (log scale)
    pred_log = model.predict(features)[0]
    pred_price = np.expm1(pred_log)
    
    # Display result
    st.markdown(f"""
    <div class="prediction-box">
        <h2>🏠 Estimated Sale Price</h2>
        <h1 style="color: #2c3e50; font-size: 48px;">${pred_price:,.2f}</h1>
        <p style="font-size: 16px;">* Based on Random Forest model (R² ≈ 0.89)</p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")
st.markdown("<p style='text-align: center; color: gray;'>Built with Streamlit & Random Forest</p>", unsafe_allow_html=True)
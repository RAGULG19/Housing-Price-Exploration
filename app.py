import joblib
import numpy as np
import pandas as pd
import streamlit as st
from prep import load, NUM, CAT

st.set_page_config(page_title="Fair price check, Bengaluru homes")


@st.cache_resource
def get_model():
    return joblib.load("model.joblib")


@st.cache_data
def get_data():
    return load()


m, df = get_model(), get_data()

st.title("Is this house priced fairly?")
st.write("Enter a Bengaluru listing to compare its asking price with similar homes.")

places = df.location.value_counts()
location = st.selectbox("Location", sorted(places[places >= 10].index))
area_type = st.selectbox("Area type", sorted(df.area_type.unique()))
sqft = st.number_input("Total area (sq ft)", 300, 10000, 1200)
bhk = st.number_input("BHK", 1, 8, 2)
bath = st.number_input("Bathrooms", 1, 10, 2)
balcony = st.number_input("Balconies", 0, 3, 1)
asking = st.number_input("Asking price (lakhs)", 5.0, 3000.0, 70.0)

if st.button("Check price"):
    if sqft / bhk < 300 or bath > bhk + 2:
        st.error("These details look unrealistic. Check the area, BHK and bathrooms.")
        st.stop()
    row = pd.DataFrame([[sqft, bhk, bath, balcony, location, area_type]],
                       columns=NUM + CAT)
    price = float(np.exp(m["pipe"].predict(row))[0])
    low, high = price * m["low"], price * m["high"]

    st.subheader(f"Estimated price: ₹{price:.1f} lakhs")
    st.write(f"Likely range: ₹{low:.1f} to ₹{high:.1f} lakhs")
    if asking > high:
        st.warning("The asking price is above the usual range. Negotiate or ask why.")
    elif asking < low:
        st.info("The asking price is below the usual range. Verify documents and condition.")
    else:
        st.success("The asking price is within the usual range.")

    similar = df[(df.location == location) & (df.bhk == bhk)]
    if len(similar):
        st.write(f"{len(similar)} listings with {bhk} BHK in {location}. "
                 f"Median price: ₹{similar.price.median():.1f} lakhs.")
    st.caption("Based on old listing data. Use it to learn and compare, not to decide a purchase.")

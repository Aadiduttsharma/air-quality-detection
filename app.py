
import streamlit as st
import numpy as np
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(
    page_title="AI Air Quality Detection",
    page_icon="🌍",
    layout="centered"
)

# Generate educational training data
np.random.seed(42)

X = []
y = []

for i in range(2000):
    pm25 = np.random.uniform(0, 300)
    pm10 = np.random.uniform(0, 400)
    no2 = np.random.uniform(0, 150)
    so2 = np.random.uniform(0, 100)
    co = np.random.uniform(0, 10)
    o3 = np.random.uniform(0, 200)

    score = (
        pm25 * 0.40 +
        pm10 * 0.20 +
        no2 * 0.15 +
        so2 * 0.10 +
        co * 5 +
        o3 * 0.05
    )

    if score < 50:
        quality = 0
    elif score < 100:
        quality = 1
    elif score < 160:
        quality = 2
    elif score < 230:
        quality = 3
    else:
        quality = 4

    X.append([pm25, pm10, no2, so2, co, o3])
    y.append(quality)

# Train model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X, y)

labels = [
    "Good",
    "Moderate",
    "Poor",
    "Very Poor",
    "Severe"
]

recommendations = [
    "Air quality is good. Enjoy outdoor activities.",
    "Air quality is acceptable. Sensitive people should take care.",
    "Reduce prolonged outdoor exposure.",
    "Avoid prolonged outdoor activities.",
    "Follow official health advisories."
]

# Application interface
st.title("🌍 AI Based Air Quality Detection")

st.write(
    "Enter pollution values below to detect the "
    "air quality using Artificial Intelligence."
)

st.info("This is an educational machine learning project.")

st.subheader("Enter Pollution Values")

pm25 = st.number_input("PM2.5", 0.0, 300.0, 25.0)
pm10 = st.number_input("PM10", 0.0, 400.0, 50.0)
no2 = st.number_input("NO2", 0.0, 150.0, 20.0)
so2 = st.number_input("SO2", 0.0, 100.0, 10.0)
co = st.number_input("CO", 0.0, 10.0, 1.0)
o3 = st.number_input("O3", 0.0, 200.0, 30.0)

if st.button("🔍 Detect Air Quality", type="primary"):

    input_data = np.array([[
        pm25, pm10, no2, so2, co, o3
    ]])

    prediction = model.predict(input_data)[0]

    st.subheader("Air Quality Result")

    if prediction == 0:
        st.success("🌱 " + labels[prediction])
    elif prediction == 1:
        st.info("🟡 " + labels[prediction])
    elif prediction == 2:
        st.warning("🟠 " + labels[prediction])
    else:
        st.error("🔴 " + labels[prediction])

    st.write("**Recommendation:**")
    st.write(recommendations[prediction])

    st.write("**AI Prediction:**", labels[prediction])

st.divider()

st.caption(
    "Developed as a Class 12 Artificial Intelligence Project."
)

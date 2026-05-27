import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# Load model
model = joblib.load("rf_classifier.pkl")

# Page Config
st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered"
)

# Header
st.markdown("""
# 🚢 Titanic Survival Prediction

### Random Forest Classifier Dashboard
""")

st.write(
    """
    Predict whether a passenger would survive
    using Machine Learning classification.
    """
)

st.markdown("---")

# Input Section
st.subheader("🧍 Passenger Information")

pclass = st.selectbox(
    "Passenger Class",
    [1, 2, 3]
)

sex = st.radio(
    "Gender",
    ["Male", "Female"]
)

age = st.slider(
    "Age",
    1,
    80,
    25
)

fare = st.slider(
    "Fare",
    0,
    600,
    50
)

embarked = st.selectbox(
    "Embarked Port",
    ["C", "Q", "S"]
)

# Encoding
sex = 1 if sex == "Male" else 0

embarked_map = {
    "C": 0,
    "Q": 1,
    "S": 2
}

embarked = embarked_map[embarked]

# Create dataframe
input_data = pd.DataFrame({
    'Pclass': [pclass],
    'Sex': [sex],
    'Age': [age],
    'Fare': [fare],
    'Embarked': [embarked]
})

st.markdown("---")

# Prediction
if st.button("Predict Survival"):

    prediction = model.predict(input_data)[0]

    probability = model.predict_proba(input_data)[0]

    # Result
    if prediction == 1:
        st.success("Passenger Likely to Survive ✅")
    else:
        st.error("Passenger Likely Not to Survive ❌")

    # Probability
    st.subheader("📊 Survival Probability")

    survive_prob = round(probability[1] * 100, 2)
    nonsurvive_prob = round(probability[0] * 100, 2)

    st.write(f"Survival Chance: {survive_prob}%")
    st.write(f"Non-Survival Chance: {nonsurvive_prob}%")

    # Graph
    fig, ax = plt.subplots()

    labels = ['Survive', 'Not Survive']
    values = [survive_prob, nonsurvive_prob]

    ax.pie(
        values,
        labels=labels,
        autopct='%1.1f%%'
    )

    ax.set_title("Prediction Representation")

    st.pyplot(fig)

    # Feature Importance Representation
    st.subheader("🌲 Random Forest Insights")

    st.info("""
    Random Forest uses multiple decision trees
    and combines their outputs for better accuracy.
    """)
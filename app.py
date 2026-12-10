
import streamlit as st
import pandas as pd
import joblib
import os

# Page configuration
st.set_page_config(
    page_title="Titanic Predictor",
    page_icon="🚢",
    layout="centered"
)

st.title("🚢 Titanic Survival Predictor")
st.write("Enter passenger details to predict survival probability.")

# Load saved model and features
@st.cache_resource
def load_model():
    model = joblib.load("titanic_model.pk1")
    model_features = joblib.load("model_features.pk1")

    # Check whether model is trained
    if not hasattr(model, "coef_"):
        raise ValueError(
            "Model is not trained. Please train and save "
            "your LogisticRegression model again."
        )

    return model, model_features


try:
    model, model_features = load_model()
except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()


# Passenger details
col1, col2 = st.columns(2)

with col1:
    pclass = st.selectbox("Passenger Class", [1, 2, 3], index=2)
    sex = st.radio("Sex", ["male", "female"])
    age = st.slider("Age", 0.0, 80.0, 28.0)

    embarked = st.selectbox(
        "Embarkation Port",
        ["Southampton", "Cherbourg", "Queenstown"]
    )

with col2:
    fare = st.number_input(
        "Fare Paid ($)", value=15.0, min_value=0.0
    )

    sibsp = st.number_input(
        "Siblings / Spouses aboard", value=0, min_value=0
    )

    parch = st.number_input(
        "Parents / Children aboard", value=0, min_value=0
    )


if st.button("Predict Survival", type="primary"):

    try:
        # Feature engineering
        is_male = 1 if sex == "male" else 0
        is_alone = 1 if sibsp == 0 and parch == 0 else 0
        is_adult_male = 1 if is_male and age >= 16 else 0

        # Input features
        input_data = {
            "pclass": pclass,
            "age": age,
            "sibsp": sibsp,
            "parch": parch,
            "fare": fare,
            "adult_male": is_adult_male,
            "alone": is_alone,
            "sex_male": is_male,
            "embarked_Q": 1 if embarked == "Queenstown" else 0,
            "embarked_S": 1 if embarked == "Southampton" else 0,
            "who_man": 1 if sex == "male" and age >= 16 else 0,
            "who_woman": 1 if sex == "female" and age >= 16 else 0
        }

        # Create DataFrame
        input_df = pd.DataFrame([input_data])

        # Match training features
        for feature in model_features:
            if feature not in input_df.columns:
                input_df[feature] = 0

        # Keep exact feature order
        input_df = input_df[model_features]

        # Predict
        prediction = model.predict(input_df)[0]
        probabilities = model.predict_proba(input_df)[0]

        # Get survival probability
        survival_index = list(model.classes_).index(1)
        prob_survived = probabilities[survival_index]

        st.divider()

        if prediction == 1:
            st.success(
                f"🎉 Survived! Survival Chance: "
                f"{prob_survived * 100:.1f}%"
            )
        else:
            st.error(
                f"Did not survive. Survival Chance: "
                f"{prob_survived * 100:.1f}%"
            )

        st.progress(float(prob_survived))

        st.write(
            f"**Survival Probability:** "
            f"{prob_survived * 100:.1f}%"
        )

    except Exception as e:
        st.error(f"Prediction error: {e}")


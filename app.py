
import streamlit as st
import pandas as pd
import joblib
import os

# ---------------------------------
# Page Configuration
# ---------------------------------
st.set_page_config(
    page_title="Knee Treatment Prediction",
    page_icon="🦵",
    layout="centered"
)

st.title("🦵 Knee Treatment Prediction System")
st.write("Enter the knee signal features to predict the advised treatment.")

# ---------------------------------
# Load Trained Model
# ---------------------------------
MODEL_PATH = "knee_treatment_model.pkl"

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    return joblib.load(MODEL_PATH)

model = load_model()

if model is None:
    st.error(
        "Model file not found! "
        "Keep knee_treatment_model.pkl in the same folder as app.py."
    )
    st.stop()

# ---------------------------------
# Input Features
# ---------------------------------
st.subheader("Enter Input Features")

rms_amplitude = st.number_input(
    "RMS Amplitude",
    value=1.10,
    format="%.6f"
)

peak_frequency = st.number_input(
    "Peak Frequency",
    value=20.0,
    format="%.6f"
)

spectral_entropy = st.number_input(
    "Spectral Entropy",
    value=-2400.0,
    format="%.6f"
)

zero_crossing_rate = st.number_input(
    "Zero Crossing Rate",
    value=0.0,
    format="%.6f"
)

mean_frequency = st.number_input(
    "Mean Frequency",
    value=42.0,
    format="%.6f"
)

# ---------------------------------
# Prediction
# ---------------------------------
if st.button("Predict Treatment", type="primary"):

    input_data = pd.DataFrame([{
        "rms_amplitude": rms_amplitude,
        "peak_frequency": peak_frequency,
        "spectral_entropy": spectral_entropy,
        "zero_crossing_rate": zero_crossing_rate,
        "mean_frequency": mean_frequency
    }])

    try:
        prediction = model.predict(input_data)[0]

        st.subheader("Prediction Result")

        st.success(f"Predicted Treatment: {prediction}")

        # Show probabilities
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(input_data)[0]

            probability_df = pd.DataFrame({
                "Treatment": model.classes_,
                "Probability (%)": probabilities * 100
            })

            probability_df = probability_df.sort_values(
                by="Probability (%)",
                ascending=False
            )

            st.subheader("Prediction Probabilities")

            st.dataframe(
                probability_df.style.format({
                    "Probability (%)": "{:.2f}%"
                }),
                use_container_width=True
            )

            st.bar_chart(
                probability_df.set_index("Treatment")
            )

    except Exception as e:
        st.error(f"Prediction Error: {e}")

st.caption(
    "Educational ML project only. This prediction is not medical advice."
)

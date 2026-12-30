from pathlib import Path
from typing import Any

import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "KNN_heart.pkl"
SCALER_PATH = BASE_DIR / "scaler.pkl"
COLUMNS_PATH = BASE_DIR / "columns.pkl"

EXPECTED_COLUMNS = [
    "Age",
    "RestingBP",
    "Cholesterol",
    "FastingBS",
    "MaxHR",
    "Oldpeak",
    "Sex_M",
    "ChestPainType_ATA",
    "ChestPainType_NAP",
    "ChestPainType_TA",
    "RestingECG_Normal",
    "RestingECG_ST",
    "ExerciseAngina_Y",
    "ST_Slope_Flat",
    "ST_Slope_Up",
]


@st.cache_resource
def load_artifacts() -> tuple[Any, Any, list[str]]:
    import joblib
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.preprocessing import StandardScaler

    missing_files = [
        path.name for path in (MODEL_PATH, SCALER_PATH, COLUMNS_PATH) if not path.is_file()
    ]
    if missing_files:
        raise FileNotFoundError(
            f"Required model file(s) not found in {BASE_DIR}: {', '.join(missing_files)}"
        )

    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    expected_columns = joblib.load(COLUMNS_PATH)

    if not isinstance(model, KNeighborsClassifier):
        raise TypeError(f"{MODEL_PATH.name} must contain a KNeighborsClassifier.")
    if not isinstance(scaler, StandardScaler):
        raise TypeError(f"{SCALER_PATH.name} must contain a StandardScaler.")
    if expected_columns != EXPECTED_COLUMNS:
        raise ValueError(
            f"{COLUMNS_PATH.name} does not match the feature schema expected by this app."
        )
    if model.n_features_in_ != len(expected_columns):
        raise ValueError("The model's feature count does not match columns.pkl.")
    if scaler.n_features_in_ != len(expected_columns):
        raise ValueError("The scaler's feature count does not match columns.pkl.")
    if list(scaler.feature_names_in_) != expected_columns:
        raise ValueError("The scaler's feature order does not match columns.pkl.")

    return model, scaler, expected_columns


def make_input_frame(
    age: int,
    sex: str,
    chest_pain_type: str,
    resting_bp: int,
    cholesterol: int,
    fasting_bs: int,
    resting_ecg: str,
    max_hr: int,
    exercise_angina: str,
    oldpeak: float,
    st_slope: str,
    columns: list[str],
) -> Any:
    import pandas as pd

    features = {
        "Age": age,
        "RestingBP": resting_bp,
        "Cholesterol": cholesterol,
        "FastingBS": fasting_bs,
        "MaxHR": max_hr,
        "Oldpeak": oldpeak,
        "Sex_M": int(sex == "M"),
        "ChestPainType_ATA": int(chest_pain_type == "ATA"),
        "ChestPainType_NAP": int(chest_pain_type == "NAP"),
        "ChestPainType_TA": int(chest_pain_type == "TA"),
        "RestingECG_Normal": int(resting_ecg == "Normal"),
        "RestingECG_ST": int(resting_ecg == "ST"),
        "ExerciseAngina_Y": int(exercise_angina == "Yes"),
        "ST_Slope_Flat": int(st_slope == "Flat"),
        "ST_Slope_Up": int(st_slope == "Up"),
    }
    return pd.DataFrame([[features[column] for column in columns]], columns=columns)


st.set_page_config(page_title="Heart Disease Prediction", page_icon="❤️", layout="wide")
st.title("Heart Disease Prediction")
st.caption("Enter the health measurements below to get a prediction from your trained KNN model.")
st.info(
    "This app is for educational use only and is not a medical diagnosis. "
    "Please consult a qualified healthcare professional about health concerns."
)
st.caption("Complete the fields and click Predict. Your result will appear below the form.")

with st.form("heart_prediction_form"):
    first, second, third = st.columns(3)

    with first:
        age = st.slider("Age", min_value=18, max_value=100, value=40)
        sex = st.selectbox("Sex", ["M", "F"])
        chest_pain_type = st.selectbox(
            "Chest pain type", ["ATA", "NAP", "TA", "ASY"]
        )
        resting_bp = st.number_input(
            "Resting blood pressure (mm Hg)",
            min_value=80,
            max_value=200,
            value=120,
        )

    with second:
        cholesterol = st.number_input(
            "Cholesterol (mg/dL)",
            min_value=100,
            max_value=600,
            value=200,
        )
        fasting_bs = st.selectbox(
            "Fasting blood sugar above 120 mg/dL", [0, 1]
        )
        resting_ecg = st.selectbox("Resting ECG", ["Normal", "ST", "LVH"])
        max_hr = st.slider(
            "Maximum heart rate",
            min_value=60,
            max_value=220,
            value=150,
        )

    with third:
        exercise_angina = st.selectbox("Exercise-induced angina", ["Y", "N"])
        oldpeak = st.slider(
            "Oldpeak (ST depression)",
            min_value=0.0,
            max_value=6.0,
            value=1.0,
        )
        st_slope = st.selectbox("ST slope", ["Up", "Flat", "Down"])

    submitted = st.form_submit_button("Predict", type="primary", use_container_width=True)

if submitted:
    with st.spinner("Loading the model and generating your prediction..."):
        model, scaler, expected_columns = load_artifacts()
        input_frame = make_input_frame(
            age=age,
            sex=sex,
            chest_pain_type=chest_pain_type,
            resting_bp=resting_bp,
            cholesterol=cholesterol,
            fasting_bs=fasting_bs,
            resting_ecg=resting_ecg,
            max_hr=max_hr,
            exercise_angina="Yes" if exercise_angina == "Y" else "No",
            oldpeak=oldpeak,
            st_slope=st_slope,
            columns=expected_columns,
        )
        scaled_input = scaler.transform(input_frame)
        prediction = int(model.predict(scaled_input)[0])

    if prediction == 1:
        st.warning("The model predicts possible heart disease.")
    else:
        st.success("The model does not predict heart disease.")

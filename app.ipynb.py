"""
Car Price Prediction - Streamlit Web Application
===================================================
A production-ready web app that predicts used car prices using a trained
Gradient Boosting Regressor model.

Author: Abdulrahman Hefnawey
"""

import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# ------------------------------------------------------------------
# Page Configuration
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Car Price Prediction",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best_car_price_model.pkl"
FEATURES_PATH = BASE_DIR / "feature_columns.pkl"
CATEGORIES_PATH = BASE_DIR / "categories.pkl"

# Model performance (from training/evaluation on the held-out test set)
MODEL_NAME = "Gradient Boosting Regressor"
R2_SCORE = 0.8512
MAE_SCORE = 1472.71
RMSE_SCORE = 2596.44


# ------------------------------------------------------------------
# Custom CSS
# ------------------------------------------------------------------
def load_css() -> None:
    """Inject custom CSS for a clean, professional look."""
    st.markdown(
        """
        <style>
        .main-title {
            font-size: 2.6rem;
            font-weight: 800;
            text-align: center;
            margin-bottom: 0.2rem;
        }
        .sub-title {
            font-size: 1.05rem;
            text-align: center;
            color: #8a8a8a;
            margin-bottom: 2rem;
        }
        .prediction-card {
            background: linear-gradient(135deg, #1f4037 0%, #2c7744 100%);
            padding: 2.2rem 1.5rem;
            border-radius: 18px;
            text-align: center;
            color: white;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.25);
            margin-top: 1rem;
        }
        .prediction-label {
            font-size: 1.1rem;
            font-weight: 500;
            opacity: 0.9;
            margin-bottom: 0.4rem;
        }
        .prediction-value {
            font-size: 3rem;
            font-weight: 800;
            letter-spacing: 1px;
        }
        .prediction-sub {
            font-size: 0.85rem;
            opacity: 0.75;
            margin-top: 0.5rem;
        }
        .metric-box {
            background-color: rgba(127, 127, 127, 0.08);
            border-radius: 12px;
            padding: 0.9rem;
            text-align: center;
            border: 1px solid rgba(127, 127, 127, 0.15);
        }
        .footer {
            text-align: center;
            padding: 1.5rem 0 0.5rem 0;
            color: #8a8a8a;
            font-size: 0.9rem;
            border-top: 1px solid rgba(127, 127, 127, 0.15);
            margin-top: 3rem;
        }
        section[data-testid="stSidebar"] .stMarkdown h2 {
            font-size: 1.2rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ------------------------------------------------------------------
# Resource Loading (cached so the app doesn't reload artifacts per click)
# ------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_artifacts():
    """Load the trained model and preprocessing metadata from disk.

    Returns a tuple of (model, feature_columns, categories) or raises a
    FileNotFoundError with a clear message if any artifact is missing.
    """
    missing = [
        p.name for p in (MODEL_PATH, FEATURES_PATH, CATEGORIES_PATH) if not p.exists()
    ]
    if missing:
        raise FileNotFoundError(
            f"Missing required artifact(s): {', '.join(missing)}. "
            "Make sure best_car_price_model.pkl, feature_columns.pkl, and "
            "categories.pkl are in the same folder as app.py."
        )

    model = joblib.load(MODEL_PATH)
    feature_columns = joblib.load(FEATURES_PATH)
    categories = joblib.load(CATEGORIES_PATH)
    return model, feature_columns, categories


# ------------------------------------------------------------------
# Preprocessing / Prediction Logic
# ------------------------------------------------------------------
def build_input_dataframe(
    brand: str,
    year: int,
    mileage: float,
    engine_size: float,
    fuel_type: str,
    transmission: str,
    previous_owners: int,
) -> pd.DataFrame:
    """Assemble a single-row DataFrame from raw user inputs."""
    return pd.DataFrame(
        [
            {
                "Brand": brand,
                "Year": year,
                "Mileage": mileage,
                "Engine_Size": engine_size,
                "Fuel_Type": fuel_type,
                "Transmission": transmission,
                "Previous_Owners": previous_owners,
            }
        ]
    )


def preprocess_input(raw_df: pd.DataFrame, feature_columns: list) -> pd.DataFrame:
    """Reproduce the exact training-time preprocessing on a single input row.

    Steps:
      1. One-hot encode the categorical columns (Brand, Fuel_Type, Transmission)
         the same way as training (drop_first=True equivalent behaviour is
         achieved by aligning to the saved training columns).
      2. Add any dummy columns that are missing (i.e. the category the user
         picked was the "dropped" reference category, or a category with no
         representation in this single row).
      3. Drop any extra columns not seen during training.
      4. Reorder columns to exactly match the training column order.
    """
    encoded = pd.get_dummies(
        raw_df,
        columns=["Brand", "Fuel_Type", "Transmission"],
        dtype=int,
    )

    # Add missing dummy columns (set to 0)
    for col in feature_columns:
        if col not in encoded.columns:
            encoded[col] = 0

    # Drop any extra columns not part of the training feature set
    extra_cols = [c for c in encoded.columns if c not in feature_columns]
    if extra_cols:
        encoded = encoded.drop(columns=extra_cols)

    # Reorder exactly like feature_columns.pkl
    encoded = encoded[feature_columns]

    return encoded


def predict_price(model, processed_df: pd.DataFrame) -> float:
    """Run the model prediction and guard against negative/invalid output."""
    prediction = model.predict(processed_df)[0]
    return max(float(prediction), 0.0)


# ------------------------------------------------------------------
# UI Sections
# ------------------------------------------------------------------
def render_sidebar() -> None:
    with st.sidebar:
        st.markdown("## ℹ️ Project Information")
        st.markdown("---")

        st.markdown("**🤖 Model**")
        st.write(MODEL_NAME)

        st.markdown("**📊 Performance**")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(
                f"<div class='metric-box'><b>R² Score</b><br>{R2_SCORE}</div>",
                unsafe_allow_html=True,
            )
        with col2:
            st.markdown(
                f"<div class='metric-box'><b>MAE</b><br>{MAE_SCORE}</div>",
                unsafe_allow_html=True,
            )
        st.markdown(
            f"<div class='metric-box' style='margin-top:0.6rem;'><b>RMSE</b><br>{RMSE_SCORE}</div>",
            unsafe_allow_html=True,
        )

        st.markdown("---")
        st.markdown("**📁 Dataset**")
        st.write("Used Cars Dataset")

        st.markdown("---")
        st.markdown("**🔧 How it works**")
        st.caption(
            "Enter your car's details, and the model estimates its market "
            "price based on patterns learned from historical sales data."
        )


def render_header() -> None:
    st.markdown("<div class='main-title'>🚗 Car Price Prediction</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='sub-title'>Predict the estimated market price of a used car "
        "using Machine Learning.</div>",
        unsafe_allow_html=True,
    )


def render_input_form(categories: dict):
    """Render the input widgets and return the user's selections."""
    st.markdown("### 📝 Enter Car Details")

    col1, col2 = st.columns(2)

    with col1:
        brand = st.selectbox("🏷️ Brand", options=categories.get("Brand", []))
        year = st.number_input(
            "📅 Year", min_value=1980, max_value=2026, value=2018, step=1
        )
        mileage = st.number_input(
            "🛣️ Mileage (km)", min_value=0.0, max_value=500000.0, value=50000.0, step=100.0
        )
        engine_size = st.number_input(
            "🔧 Engine Size (L)", min_value=0.5, max_value=8.0, value=2.0, step=0.1
        )

    with col2:
        fuel_type = st.selectbox("⛽ Fuel Type", options=categories.get("Fuel_Type", []))
        transmission = st.selectbox(
            "⚙️ Transmission", options=categories.get("Transmission", [])
        )
        previous_owners = st.number_input(
            "👤 Previous Owners", min_value=0, max_value=10, value=1, step=1
        )

    return brand, int(year), mileage, engine_size, fuel_type, transmission, int(previous_owners)


def render_prediction_card(price: float) -> None:
    st.markdown(
        f"""
        <div class="prediction-card">
            <div class="prediction-label">Estimated Car Price</div>
            <div class="prediction-value">${price:,.0f}</div>
            <div class="prediction-sub">Based on the vehicle details you provided</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_footer() -> None:
    st.markdown(
        "<div class='footer'>🚗 Car Price Prediction App &nbsp;|&nbsp; "
        "Developed by <b>Abdulrahman Hefnawey</b></div>",
        unsafe_allow_html=True,
    )


# ------------------------------------------------------------------
# Main App
# ------------------------------------------------------------------
def main() -> None:
    load_css()
    render_header()

    # Load model artifacts with error handling
    try:
        model, feature_columns, categories = load_artifacts()
    except FileNotFoundError as e:
        st.error(f"⚠️ {e}")
        st.stop()
    except Exception as e:  # noqa: BLE001
        st.error(f"⚠️ An unexpected error occurred while loading the model: {e}")
        st.stop()

    render_sidebar()

    with st.container():
        (
            brand,
            year,
            mileage,
            engine_size,
            fuel_type,
            transmission,
            previous_owners,
        ) = render_input_form(categories)

        st.markdown("<br>", unsafe_allow_html=True)
        predict_clicked = st.button("🔮 Predict Price", use_container_width=True, type="primary")

        if predict_clicked:
            # Basic input validation
            errors = []
            if mileage < 0:
                errors.append("Mileage cannot be negative.")
            if engine_size <= 0:
                errors.append("Engine size must be greater than zero.")
            if year < 1980 or year > 2026:
                errors.append("Please enter a realistic year.")

            if errors:
                for err in errors:
                    st.warning(f"⚠️ {err}")
            else:
                try:
                    raw_df = build_input_dataframe(
                        brand,
                        year,
                        mileage,
                        engine_size,
                        fuel_type,
                        transmission,
                        previous_owners,
                    )
                    processed_df = preprocess_input(raw_df, feature_columns)
                    predicted_price = predict_price(model, processed_df)

                    st.markdown("### 💰 Prediction Result")
                    render_prediction_card(predicted_price)

                    with st.expander("🔍 View input summary"):
                        st.dataframe(raw_df, use_container_width=True)

                except Exception as e:  # noqa: BLE001
                    st.error(f"⚠️ Something went wrong while generating the prediction: {e}")

    render_footer()


if __name__ == "__main__":
    main()

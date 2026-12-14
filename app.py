
import streamlit as st
import numpy as np
import joblib
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Laptop Price Predictor",
    page_icon="💻",
    layout="wide"
)

# Model directory
BASE_DIR = Path(__file__).resolve().parent

# Load trained model
@st.cache_resource
def load_model():
    return joblib.load(BASE_DIR / "laptop_price_model_random_forest.pkl")

model = load_model()

# Set True if model was trained on scaled data
USE_SCALER = False

if USE_SCALER:
    scaler = joblib.load(BASE_DIR / "scaler.pkl")

# Encoding dictionaries
processor_dict = {
    "AMD Ryzen 3": 0,
    "AMD Ryzen 5": 1,
    "AMD Ryzen 7": 2,
    "AMD Ryzen 9": 3,
    "Intel i3": 4,
    "Intel i5": 5,
    "Intel i7": 6,
    "Intel i9": 7
}

ram_dict = {
    4: 0,
    8: 1,
    16: 2,
    32: 3,
    64: 4
}

storage_dict = {
    "1TB HDD": 0,
    "1TB SSD": 1,
    "256GB SSD": 2,
    "2TB SSD": 3,
    "512GB SSD": 4
}

gpu_dict = {
    "AMD Radeon RX 6600": 0,
    "AMD Radeon RX 6800": 1,
    "Integrated": 2,
    "Nvidia GTX 1650": 3,
    "Nvidia RTX 2060": 4,
    "Nvidia RTX 3060": 5,
    "Nvidia RTX 3080": 6
}

screen_dict = {
    13.3: 0,
    14.0: 1,
    15.6: 2,
    16.0: 3,
    17.3: 4
}

resolution_dict = {
    "1366x768": 0,
    "1920x1080": 1,
    "2560x1440": 2,
    "3840x2160": 3
}

os_dict = {
    "FreeDOS": 0,
    "Linux": 1,
    "Windows": 2,
    "macOS": 3
}

# Application heading
st.title("💻 Laptop Price Prediction")

st.subheader("Powered by Machine Learning")

st.write(
    "Select your preferred laptop specifications "
    "to estimate its price."
)

st.divider()

# User inputs
with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:

        processor = st.selectbox(
            "Select Processor",
            list(processor_dict.keys())
        )

        ram = st.selectbox(
            "Select RAM (GB)",
            list(ram_dict.keys())
        )

        storage = st.selectbox(
            "Select Storage",
            list(storage_dict.keys())
        )

        gpu = st.selectbox(
            "Select Graphics Card",
            list(gpu_dict.keys())
        )

    with col2:

        screen = st.selectbox(
            "Select Screen Size (inches)",
            list(screen_dict.keys())
        )

        resolution = st.selectbox(
            "Select Screen Resolution",
            list(resolution_dict.keys())
        )

        operating_system = st.selectbox(
            "Select Operating System",
            list(os_dict.keys())
        )

    predict_button = st.form_submit_button(
        "🔮 Predict Laptop Price",
        use_container_width=True
    )

# Prediction
if predict_button:

    try:

        input_data = np.array([[
            processor_dict[processor],
            ram_dict[ram],
            storage_dict[storage],
            gpu_dict[gpu],
            screen_dict[screen],
            resolution_dict[resolution],
            os_dict[operating_system]
        ]])

        # Apply scaling if used during training
        if USE_SCALER:
            input_data = scaler.transform(input_data)

        # Predict price
        prediction = model.predict(input_data)

        price = float(prediction[0])

        st.divider()

        st.success("Prediction Successful!")

        st.metric(
            label="Estimated Laptop Price",
            value=f"{price:,.2f}"
        )

        # Display selected specifications
        st.subheader("Selected Laptop Specifications")

        st.table({
            "Specification": [
                "Processor",
                "RAM",
                "Storage",
                "Graphics Card",
                "Screen Size",
                "Resolution",
                "Operating System"
            ],
            "Selected Value": [
                processor,
                str(ram) + " GB",
                storage,
                gpu,
                str(screen) + " inches",
                resolution,
                operating_system
            ]
        })

    except Exception as e:

        st.error(f"Prediction failed: {e}")

# Sidebar
st.sidebar.title("About This Project")

st.sidebar.info(
    "This application uses a trained Machine "
    "Learning regression model to estimate laptop "
    "prices based on hardware specifications."
)

st.sidebar.subheader("Technologies Used")

st.sidebar.markdown("""
- Python
- Streamlit
- NumPy
- Pandas
- Scikit-learn
- Joblib
""")

st.sidebar.subheader("Developer")

st.sidebar.markdown(
    "[Visit My Portfolio](https://prikshitcsengineer.com)"
)

# Footer
st.divider()

st.caption(
    "Laptop Price Prediction | "
    "Machine Learning Project"
)

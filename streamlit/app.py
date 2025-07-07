import streamlit as st
import numpy as np
import pandas as pd
from PIL import Image
import os

# ─── Dummy Setup ───────────────────────────────────────────────────────────────
# Replace your real model/objects with these stand-ins

# 1) Feature columns
feature_cols = ['dummy_feature']

# 2) Selected features (for slicing)
selected_features = ['dummy_feature']

# 3) Dummy QuantileTransformer substitute
class DummyQT:
    def transform(self, X):
        # X: DataFrame of zeros → just return its values
        return X.values

qt = DummyQT()

# 4) Dummy model that always outputs “No Cancer” with 50% probability
class DummyModel:
    def predict(self, X):
        return [0]  # 0 = “No Cancer”
    def predict_proba(self, X):
        return [[0.5, 0.5]]  # [P(no), P(yes)]

model = DummyModel()

# 5) Dummy feature extractor (returns zeros for every feature_col)
def extract_radiomic_features(image_path):
    return {col: 0 for col in feature_cols}
# ────────────────────────────────────────────────────────────────────────────────

# Streamlit app configuration
st.set_page_config(page_title="Pancreatic Cancer Detection", layout="wide")

# Header with logos
col1, col2, col3 = st.columns([1, 6, 1])
with col1:
    st.image('dfci_logo.png', width=800)
with col2:
    st.markdown(
        "<h1 style='text-align: center;'>Pancreatic Cancer Detection</h1>",
        unsafe_allow_html=True
    )
with col3:
    st.image('harvard_med_logo.png', width=800)

# Sidebar navigation
st.sidebar.title("Navigation")
app_mode = st.sidebar.selectbox(
    "Choose Application",
    ["Predict Cancer", "About", "Help"]
)

# ─── Main Content ───────────────────────────────────────────────────────────────
if app_mode == "Predict Cancer":
    st.write("Upload a 2D CT scan image (PNG or JPG) focused on the pancreas region to get a prediction.")
    uploaded_file = st.file_uploader("Choose an image...", type=['png', 'jpg'])

    if uploaded_file is not None:
        # Save and display the image
        temp_file = 'temp_image.png'
        with open(temp_file, 'wb') as f:
            f.write(uploaded_file.getbuffer())
        image = Image.open(temp_file)
        st.image(image, caption='Uploaded Image', use_column_width=True)

        with st.spinner('Processing image and extracting features...'):
            # Dummy feature extraction
            features_dict = extract_radiomic_features(temp_file)

            # Build DataFrame
            features_df = pd.DataFrame([features_dict])
            for col in feature_cols:
                if col not in features_df.columns:
                    features_df[col] = 0
            features_df = features_df[feature_cols]

            # Transform & select features
            features_transformed = qt.transform(features_df)
            selected_indices = [feature_cols.index(f) for f in selected_features]
            input_features = features_transformed[:, selected_indices]

            prediction = model.predict(input_features)
            proba = model.predict_proba(input_features)
            probability = proba[0][1]

        # Show results
        st.subheader("Prediction Results")
        st.write(f"**Prediction**: {'Cancer' if prediction[0] == 1 else 'No Cancer'}")
        st.write(f"**Probability of Cancer**: {probability:.2f}")

        # Cleanup
        os.remove(temp_file)

        st.info("**Note**: This is a prototype. Predictions are dummy values and not clinically valid.")

elif app_mode == "About":
    st.write("""
    ### About This Application
    Prototype developed at Imperial College London in collaboration with Harvard Medical School and Dana-Farber Cancer Institute.
    Uses a dummy pipeline to demonstrate the UI.
    """)

elif app_mode == "Help":
    st.write("""
    ### Help
    - **Upload**: Select a PNG or JPG image.
    - **Prediction**: The app will display a dummy prediction.
    - **Limitations**: This demo uses fake data—results are for illustration only.
    - **Contact**: [GitHub Repo](https://github.com/ese-ada-loveace-2024/irp-bcp24.git)
    """)
# ────────────────────────────────────────────────────────────────────────────────

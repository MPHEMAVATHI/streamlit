"""
Lung Cancer CT Scan Classification using Xception
--------------------------------------------------
A Streamlit web application that uses a transfer-learning Xception
model to classify chest CT scan images into one of four categories:
adenocarcinoma, large cell carcinoma, normal, or squamous cell carcinoma.

This application is an educational/research prototype. It is NOT a
diagnostic medical device and must never be used as a substitute for
professional medical evaluation.

Author: (your name here)
License: MIT
"""

import os

import numpy as np
import streamlit as st
from PIL import Image, UnidentifiedImageError

# TensorFlow is imported lazily inside load_model() so that the rest of
# the app (page config, UI) can render even if TF is slow to import.
import tensorflow as tf


# ============================================================
# CONFIGURATION
# ============================================================

APP_TITLE = "Lung Cancer CT Scan Classification"
APP_SUBTITLE = "Xception Transfer-Learning Prototype"

MODEL_DIR = "model"
MODEL_FILENAME = "lung_cancer_xception_93_model.h5"
MODEL_PATH = os.path.join(MODEL_DIR, MODEL_FILENAME)

IMAGE_SIZE = (350, 350)  # (width, height) — matches training pipeline

# IMPORTANT: order must exactly match the model's output neuron order
CLASS_LABELS = [
    "adenocarcinoma",
    "large.cell.carcinoma",
    "normal",
    "squamous.cell.carcinoma",
]

# Human-readable display names for the UI
DISPLAY_NAMES = {
    "adenocarcinoma": "Adenocarcinoma",
    "large.cell.carcinoma": "Large Cell Carcinoma",
    "normal": "Normal",
    "squamous.cell.carcinoma": "Squamous Cell Carcinoma",
}

SUPPORTED_FORMATS = ["png", "jpg", "jpeg"]


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# STYLING
# ============================================================

CUSTOM_CSS = """
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #103c5e;
        margin-bottom: 0;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #5a7185;
        margin-top: 0;
        margin-bottom: 1.5rem;
    }
    .section-card {
        background-color: #f7f9fb;
        border: 1px solid #e3e9ee;
        border-radius: 10px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1rem;
    }
    .result-normal {
        background-color: #e8f7ee;
        border: 1px solid #34a853;
        border-radius: 10px;
        padding: 1.25rem 1.5rem;
    }
    .result-abnormal {
        background-color: #fdeceb;
        border: 1px solid #e15347;
        border-radius: 10px;
        padding: 1.25rem 1.5rem;
    }
    .disclaimer-box {
        background-color: #fff8e6;
        border: 1px solid #f0c454;
        border-radius: 10px;
        padding: 1rem 1.25rem;
        font-size: 0.9rem;
        color: #6b5900;
    }
    .prob-label {
        font-weight: 600;
        color: #103c5e;
    }
    footer {visibility: hidden;}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ============================================================
# MODEL LOADING (cached so it only loads once per session)
# ============================================================

@st.cache_resource(show_spinner=False)
def load_model():
    """
    Load the trained Xception classification model from disk.

    Returns:
        tf.keras.Model or None: the loaded model, or None if loading failed.
        str or None: an error message if loading failed, else None.
    """
    if not os.path.exists(MODEL_PATH):
        return None, (
            "Trained model not found. Please place "
            f"{MODEL_FILENAME} inside the model folder."
        )

    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        return model, None
    except Exception as exc:  # noqa: BLE001 - surface any load error to the UI
        return None, f"Failed to load the model. Details: {exc}"


# ============================================================
# IMAGE PREPROCESSING
# ============================================================

def preprocess_image(pil_image):
    """
    Preprocess a PIL image using the exact same steps used during
    training:
        1. Convert to RGB
        2. Resize to 350x350
        3. Convert to NumPy array
        4. Rescale pixel values to [0, 1] (divide by 255.0)
        5. Add a batch dimension

    Args:
        pil_image (PIL.Image.Image): the raw uploaded image.

    Returns:
        np.ndarray: preprocessed image array of shape (1, 350, 350, 3)
    """
    image = pil_image.convert("RGB")
    image = image.resize(IMAGE_SIZE)

    image_array = np.array(image, dtype=np.float32)
    image_array = image_array / 255.0
    image_array = np.expand_dims(image_array, axis=0)

    return image_array


def run_prediction(model, pil_image):
    """
    Run the model on a preprocessed image and return prediction details.

    Returns:
        dict with keys: predicted_label, predicted_display, confidence,
        probabilities (dict of label -> percentage)
    """
    processed = preprocess_image(pil_image)
    predictions = model.predict(processed, verbose=0)[0]

    predicted_index = int(np.argmax(predictions))
    predicted_label = CLASS_LABELS[predicted_index]
    confidence = float(predictions[predicted_index]) * 100.0

    probabilities = {
        CLASS_LABELS[i]: float(predictions[i]) * 100.0
        for i in range(len(CLASS_LABELS))
    }

    return {
        "predicted_label": predicted_label,
        "predicted_display": DISPLAY_NAMES[predicted_label],
        "confidence": confidence,
        "probabilities": probabilities,
    }


# ============================================================
# SESSION STATE
# ============================================================

if "prediction_result" not in st.session_state:
    st.session_state.prediction_result = None

if "uploaded_image" not in st.session_state:
    st.session_state.uploaded_image = None


def reset_app():
    """Clear the current image and prediction to start a new analysis."""
    st.session_state.prediction_result = None
    st.session_state.uploaded_image = None


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown("### 🫁 About This Project")
    st.write(
        "This application classifies chest CT scan images into four "
        "categories using a transfer-learning model built on the "
        "Xception architecture pretrained on ImageNet."
    )

    st.markdown("### 🔬 Model Architecture")
    st.markdown(
        """
        - **Base model:** Xception (ImageNet weights, frozen)
        - **Head:** GlobalAveragePooling2D → Dense(4, softmax)
        - **Input size:** 350 × 350 × 3 (RGB)
        - **Preprocessing:** pixel values scaled to [0, 1]
        """
    )

    st.markdown("### 🏷️ Prediction Classes")
    for label in CLASS_LABELS:
        st.markdown(f"- {DISPLAY_NAMES[label]}")

    st.markdown("---")
    st.caption(
        "Educational/research prototype. Not a certified diagnostic tool."
    )


# ============================================================
# HEADER
# ============================================================

st.markdown(f'<p class="main-header">🫁 {APP_TITLE}</p>', unsafe_allow_html=True)
st.markdown(f'<p class="sub-header">{APP_SUBTITLE}</p>', unsafe_allow_html=True)

st.markdown(
    """
    <div class="section-card">
    This tool uses a deep learning model built on the <b>Xception</b>
    convolutional neural network to analyze chest CT scan images and
    classify them into one of four categories: <b>adenocarcinoma</b>,
    <b>large cell carcinoma</b>, <b>normal</b>, or
    <b>squamous cell carcinoma</b>. The model was trained using transfer
    learning, with a frozen Xception backbone pretrained on ImageNet and
    a custom classification head trained on labeled CT scan data.
    </div>
    """,
    unsafe_allow_html=True,
)

st.write("")


# ============================================================
# MODEL STATUS
# ============================================================

model, model_error = load_model()

if model_error:
    st.error(model_error)
    st.info(
        "The application cannot run predictions until a valid model file "
        f"is placed at `{MODEL_PATH}`. See the README for instructions."
    )


# ============================================================
# MAIN WORKFLOW: UPLOAD
# ============================================================

col_upload, col_preview = st.columns([1, 1], gap="large")

with col_upload:
    st.markdown("### 📤 Upload CT Scan")
    uploaded_file = st.file_uploader(
        "Upload a chest CT scan image",
        type=SUPPORTED_FORMATS,
        help="Supported formats: PNG, JPG, JPEG",
    )

    if uploaded_file is not None:
        try:
            pil_image = Image.open(uploaded_file)
            pil_image.verify()  # sanity-check the file is a valid image
            # Re-open after verify(), since verify() invalidates the file object
            uploaded_file.seek(0)
            pil_image = Image.open(uploaded_file)
            st.session_state.uploaded_image = pil_image
            st.session_state.prediction_result = None
        except (UnidentifiedImageError, OSError):
            st.error(
                "The uploaded file could not be read as a valid image. "
                "Please upload a PNG, JPG, or JPEG file."
            )
            st.session_state.uploaded_image = None

    predict_clicked = st.button(
        "🔍 Predict CT Scan",
        type="primary",
        use_container_width=True,
        disabled=(st.session_state.uploaded_image is None or model is None),
    )

    reset_clicked = st.button(
        "🔄 Reset / New Prediction",
        use_container_width=True,
    )

    if reset_clicked:
        reset_app()
        st.rerun()

with col_preview:
    st.markdown("### 🖼️ Image Preview")
    if st.session_state.uploaded_image is not None:
        st.image(
            st.session_state.uploaded_image,
            caption="Uploaded CT Scan",
            use_container_width=True,
        )
    else:
        st.info("Upload a CT scan image to see a preview here.")


# ============================================================
# RUN PREDICTION
# ============================================================

if predict_clicked and st.session_state.uploaded_image is not None and model is not None:
    with st.spinner("Analyzing CT scan..."):
        try:
            st.session_state.prediction_result = run_prediction(
                model, st.session_state.uploaded_image
            )
        except Exception as exc:  # noqa: BLE001
            st.error(f"An error occurred while running the prediction: {exc}")
            st.session_state.prediction_result = None


# ============================================================
# DISPLAY RESULTS
# ============================================================

result = st.session_state.prediction_result

if result is not None:
    st.write("---")
    st.markdown("## 📊 Prediction Result")

    is_normal = result["predicted_label"] == "normal"
    result_class = "result-normal" if is_normal else "result-abnormal"
    status_icon = "✅" if is_normal else "⚠️"
    status_text = "No Abnormality Detected" if is_normal else "Abnormal Pattern Detected"

    st.markdown(
        f"""
        <div class="{result_class}">
        <h3>{status_icon} {status_text}</h3>
        <p style="font-size:1.1rem;">
        <b>Predicted Class:</b> {result['predicted_display']}<br>
        <b>Confidence:</b> {result['confidence']:.2f}%
        </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")
    st.markdown("### 📈 Class Probabilities")

    prob_col1, prob_col2 = st.columns([2, 1], gap="large")

    with prob_col1:
        for label in CLASS_LABELS:
            display_name = DISPLAY_NAMES[label]
            probability = result["probabilities"][label]
            st.markdown(
                f'<span class="prob-label">{display_name}</span> — '
                f'{probability:.2f}%',
                unsafe_allow_html=True,
            )
            st.progress(min(max(probability / 100.0, 0.0), 1.0))

    with prob_col2:
        st.markdown("**Summary Table**")
        table_data = {
            "Class": [DISPLAY_NAMES[label] for label in CLASS_LABELS],
            "Probability (%)": [
                round(result["probabilities"][label], 2) for label in CLASS_LABELS
            ],
        }
        st.dataframe(table_data, use_container_width=True, hide_index=True)


# ============================================================
# MEDICAL DISCLAIMER
# ============================================================

st.write("---")
st.markdown(
    """
    <div class="disclaimer-box">
    <b>⚠️ Medical Disclaimer:</b> This application is an educational/research
    prototype for CT image classification. Model predictions should not be
    used as a substitute for professional medical diagnosis. Always consult
    a qualified healthcare provider for any medical concerns or decisions.
    </div>
    """,
    unsafe_allow_html=True,
)

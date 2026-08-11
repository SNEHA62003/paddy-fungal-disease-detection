import os
import json

import cv2
import numpy as np
import joblib
import matplotlib.pyplot as plt
from PIL import Image

import streamlit as st

# Deep Learning (only needed to load the saved CNN)
from tensorflow.keras.models import load_model as load_keras_model


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Paddy Disease Detection",
    page_icon="🌾",
    layout="centered"
)


# ============================================================
# CUSTOM CSS — Agriculture / greenish theme
# ============================================================

st.markdown(
    """
    <style>

    /* ---------- App background ---------- */
    .stApp {
        background: radial-gradient(circle at 15% 0%, #eafff2 0%, transparent 40%),
                    radial-gradient(circle at 90% 10%, #d7f2da 0%, transparent 35%),
                    linear-gradient(160deg, #e9f7ef 0%, #d3ecda 45%, #bfe3c6 100%);
        background-attachment: fixed;
    }

    /* Hide default Streamlit chrome for a cleaner look */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {background: transparent !important;}

    /* ---------- Top banner ---------- */
    .top-banner {
        background: linear-gradient(120deg, #1b4332, #2d6a4f 55%, #40916c);
        padding: 22px 26px;
        border-radius: 18px;
        box-shadow: 0 10px 28px rgba(27, 67, 50, 0.35);
        margin-bottom: 22px;
        border: 1px solid rgba(255,255,255,0.15);
    }

    .main-title {
        text-align: center;
        color: #ffffff;
        font-size: 34px;
        font-weight: 800;
        letter-spacing: 0.3px;
        margin-bottom: 6px;
        text-shadow: 0 2px 6px rgba(0,0,0,0.25);
    }

    .subtitle {
        text-align: center;
        color: #d8f3dc;
        font-size: 16px;
        font-weight: 400;
        margin-bottom: 0;
    }

    /* ---------- Content cards ----------
       These target the real Streamlit container wrapper created by
       st.container(key="..."), so the box always wraps its actual
       content — no more empty floating boxes. */
    .st-key-home_card,
    .st-key-results_card,
    .st-key-measures_card {
        background-color: rgba(255, 255, 255, 0.96);
        padding: 28px;
        border-radius: 20px;
        box-shadow: 0 8px 26px rgba(27, 67, 50, 0.14);
        margin-bottom: 22px;
        border-top: 5px solid #40916c;
    }

    .result-box {
        background: linear-gradient(135deg, #f1faee, #e6f4ea);
        padding: 22px;
        border-radius: 16px;
        border-left: 6px solid #2d6a4f;
        margin-bottom: 20px;
        box-shadow: 0 4px 14px rgba(0,0,0,0.05);
    }

    .result-box p, .result-box li {
        font-size: 16px;
        color: #1b4332;
    }

    /* ---------- Section headings ---------- */
    h1, h2, h3 {
        color: #1b4332 !important;
    }

    /* ---------- Buttons ---------- */
    div.stButton > button {
        width: 100%;
        border-radius: 12px;
        font-size: 20px !important;
        font-weight: 700;
        padding: 0.85em 0.6em;
        color: #ffffff !important;
        background: linear-gradient(135deg, #52b788, #2d6a4f) !important;
        border: none !important;
        box-shadow: 0 6px 16px rgba(45, 106, 79, 0.35);
        transition: transform 0.12s ease, box-shadow 0.12s ease, background 0.2s ease;
    }

    div.stButton > button:hover {
        background: linear-gradient(135deg, #40916c, #1b4332) !important;
        box-shadow: 0 8px 20px rgba(27, 67, 50, 0.45);
        transform: translateY(-2px);
        color: #ffffff !important;
    }

    div.stButton > button:active {
        transform: translateY(0px);
    }

    div.stButton > button p {
        color: #ffffff !important;
        font-weight: 700 !important;
        font-size: 20px !important;
    }

    /* ---------- File uploader ---------- */
    [data-testid="stFileUploaderDropzone"] {
        background-color: #f1faee !important;
        border: 2px dashed #52b788 !important;
        border-radius: 16px !important;
    }

    [data-testid="stFileUploaderDropzone"]:hover {
        border-color: #2d6a4f !important;
        background-color: #e6f4ea !important;
    }

    /* ---------- Metrics ---------- */
    [data-testid="stMetric"] {
        background: linear-gradient(135deg, #ffffff, #eafff2);
        border-radius: 14px;
        padding: 14px 10px;
        border: 1px solid #b7e4c7;
        box-shadow: 0 4px 12px rgba(0,0,0,0.06);
        text-align: center;
    }

    [data-testid="stMetricValue"] {
        color: #1b4332 !important;
        font-weight: 800 !important;
    }

    [data-testid="stMetricLabel"] {
        color: #40916c !important;
        font-weight: 600 !important;
    }

    /* ---------- Alerts (info / success / warning / error) ---------- */
    div[data-testid="stAlert"] {
        border-radius: 14px !important;
    }

    /* ---------- General body text ---------- */
    .stMarkdown, .stText, p, li {
        color: #1b4332;
    }

    /* ---------- Image caption ---------- */
    [data-testid="stImageCaption"] {
        color: #40916c !important;
        font-weight: 600;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# SAVED MODELS PATH
# ============================================================
# The app no longer trains on startup. Run train.py locally once
# (against your full dataset) to produce the 'saved_models' folder,
# then deploy that folder alongside app.py — NOT the dataset itself.

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

SAVED_MODELS_DIR = os.path.join(BASE_DIR, "saved_models")


# ============================================================
# CLASS INFORMATION
# ============================================================

CLASS_TO_INDEX = {
    "Healthy Rice Leaf": 0,
    "Leaf Blast": 1,
    "Brown Spot": 2,
    "Leaf scald": 3,
    "Sheath Blight": 4
}

INDEX_TO_CLASS = {
    value: key
    for key, value in CLASS_TO_INDEX.items()
}


# ============================================================
# MANAGEMENT TIPS
# ============================================================

MANAGEMENT_TIPS = {

    "Healthy Rice Leaf": [
        "No disease treatment is required.",
        "Maintain proper irrigation and nutrient management.",
        "Continue monitoring the crop regularly."
    ],

    "Leaf Blast": [
        "Use resistant rice varieties.",
        "Avoid excessive nitrogen application.",
        "Maintain proper field drainage.",
        "Use recommended fungicides such as Tricyclazole when required."
    ],

    "Brown Spot": [
        "Use disease-free and healthy seeds.",
        "Maintain balanced potassium and nitrogen levels.",
        "Improve field sanitation.",
        "Use recommended fungicides such as Mancozeb when required."
    ],

    "Leaf scald": [
        "Use resistant varieties where available.",
        "Avoid excessive nitrogen application.",
        "Maintain good field drainage.",
        "Use recommended fungicides according to agricultural guidance."
    ],

    "Sheath Blight": [
        "Maintain proper spacing between plants.",
        "Avoid excessive nitrogen.",
        "Improve field drainage and air circulation.",
        "Use recommended biological or chemical control when required."
    ]
}


# ============================================================
# VANDER-STYLE FEATURE EXTRACTION
# ============================================================

def extract_vander_features_from_array(img_bgr):

    # HSV histogram
    hsv = cv2.cvtColor(
        img_bgr,
        cv2.COLOR_BGR2HSV
    )

    hist = cv2.calcHist(
        [hsv],
        [0, 1, 2],
        None,
        [8, 8, 8],
        [0, 180, 0, 256, 0, 256]
    )

    hist = cv2.normalize(
        hist,
        hist
    ).flatten()

    # Grayscale statistics
    gray = cv2.cvtColor(
        img_bgr,
        cv2.COLOR_BGR2GRAY
    )

    mean_gray = float(
        np.mean(gray)
    )

    std_gray = float(
        np.std(gray)
    )

    # Green-red vegetation index
    b, g, r = cv2.split(
        img_bgr.astype(np.float32)
    )

    ndvi = (
        (g - r) /
        (g + r + 1e-6)
    )

    ndvi_mean = float(
        np.mean(ndvi)
    )

    ndvi_std = float(
        np.std(ndvi)
    )

    features = np.hstack(
        [
            hist,
            mean_gray,
            std_gray,
            ndvi_mean,
            ndvi_std
        ]
    )

    return features


def extract_vander_features(pil_image):

    rgb = np.array(
        pil_image.convert("RGB")
    )

    bgr = cv2.cvtColor(
        rgb,
        cv2.COLOR_RGB2BGR
    )

    bgr = cv2.resize(
        bgr,
        (128, 128)
    )

    return extract_vander_features_from_array(
        bgr
    )


# ============================================================
# SEVERITY ESTIMATION
# ============================================================

def estimate_severity(image_bgr):

    gray = cv2.cvtColor(
        image_bgr,
        cv2.COLOR_BGR2GRAY
    )

    _, threshold = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY_INV +
        cv2.THRESH_OTSU
    )

    affected_pixels = cv2.countNonZero(
        threshold
    )

    total_pixels = (
        image_bgr.shape[0] *
        image_bgr.shape[1]
    )

    percentage = (
        affected_pixels /
        (total_pixels + 1e-6)
    ) * 100

    percentage = min(
        max(percentage, 0),
        100
    )

    if percentage < 25:
        severity = "Mild"

    elif percentage < 50:
        severity = "Moderate"

    elif percentage < 75:
        severity = "Severe"

    else:
        severity = "Profound"

    return severity, round(
        percentage,
        2
    )


# ============================================================
# LOAD SAVED MODELS
# ============================================================
# Models are trained separately by train.py and saved into
# 'saved_models'. This keeps the deployed app lightweight and fast
# to start — no dataset needed on the server, no training at runtime.

@st.cache_resource(
    show_spinner=False
)
def load_models():

    rf_path = os.path.join(SAVED_MODELS_DIR, "rf_model.joblib")
    xgb_path = os.path.join(SAVED_MODELS_DIR, "xgb_model.joblib")
    cnn_path = os.path.join(SAVED_MODELS_DIR, "cnn_model.keras")
    accuracies_path = os.path.join(SAVED_MODELS_DIR, "accuracies.json")

    missing = [
        p for p in [rf_path, xgb_path, cnn_path, accuracies_path]
        if not os.path.exists(p)
    ]

    if missing:
        raise FileNotFoundError(
            "Saved model files are missing:\n"
            + "\n".join(missing)
            + "\n\nRun 'python train.py' locally first to generate the "
            "'saved_models' folder, then include it alongside app.py."
        )

    rf_model = joblib.load(rf_path)
    xgb_model = joblib.load(xgb_path)
    cnn_model = load_keras_model(cnn_path)

    with open(accuracies_path, "r") as f:
        accuracies = json.load(f)

    return rf_model, xgb_model, cnn_model, accuracies



# ============================================================
# PREDICTION
# ============================================================

def predict_all_models(
    image,
    rf_model,
    xgb_model,
    cnn_model,
    accuracies
):

    rgb = np.array(
        image.convert("RGB")
    )

    bgr = cv2.cvtColor(
        rgb,
        cv2.COLOR_RGB2BGR
    )

    # --------------------------------------------------------
    # XGBoost
    # --------------------------------------------------------

    features = extract_vander_features(
        image
    ).reshape(
        1, -1
    )

    xgb_prediction = int(
        xgb_model.predict(
            features
        )[0]
    )

    # --------------------------------------------------------
    # Random Forest
    # --------------------------------------------------------

    rf_prediction = int(
        rf_model.predict(
            features
        )[0]
    )

    # --------------------------------------------------------
    # CNN
    # --------------------------------------------------------

    cnn_image = np.array(
        image.resize(
            (128, 128)
        )
    ).astype(
        "float32"
    ) / 255.0

    cnn_probabilities = cnn_model.predict(
        cnn_image.reshape(
            1,
            128,
            128,
            3
        ),
        verbose=0
    )[0]

    cnn_prediction = int(
        np.argmax(
            cnn_probabilities
        )
    )

    # --------------------------------------------------------
    # Class names
    # --------------------------------------------------------

    xgb_name = INDEX_TO_CLASS[
        xgb_prediction
    ]

    rf_name = INDEX_TO_CLASS[
        rf_prediction
    ]

    cnn_name = INDEX_TO_CLASS[
        cnn_prediction
    ]

    # --------------------------------------------------------
    # Severity
    # --------------------------------------------------------

    resized_bgr = cv2.resize(
        bgr,
        (128, 128)
    )

    severity, affected_percentage = (
        estimate_severity(
            resized_bgr
        )
    )

    # ========================================================
    # SEVERITY GRAPH
    # ========================================================

    severity_fig, severity_ax = plt.subplots(
        figsize=(6, 4)
    )

    healthy_percentage = (
        100 - affected_percentage
    )

    severity_ax.bar(
        [
            "Healthy Area",
            "Affected Area"
        ],
        [
            healthy_percentage,
            affected_percentage
        ],
        color=["#52b788", "#e07a5f"]
    )

    severity_ax.set_ylim(
        0,
        100
    )

    severity_ax.set_ylabel(
        "Percentage (%)"
    )

    severity_ax.set_title(
        f"Severity: {severity} "
        f"({affected_percentage}% affected)"
    )

    for index, value in enumerate(
        [
            healthy_percentage,
            affected_percentage
        ]
    ):

        severity_ax.text(
            index,
            value + 2,
            f"{value:.2f}%",
            ha="center"
        )

    plt.tight_layout()

    # ========================================================
    # ACCURACY COMPARISON
    # ========================================================

    comparison_fig, comparison_ax = plt.subplots(
        figsize=(7, 4)
    )

    model_names = list(
        accuracies.keys()
    )

    accuracy_values = list(
        accuracies.values()
    )

    bars = comparison_ax.bar(
        model_names,
        accuracy_values,
        color=["#2d6a4f", "#40916c", "#74c69d"]
    )

    comparison_ax.set_ylim(
        0,
        100
    )

    comparison_ax.set_ylabel(
        "Accuracy (%)"
    )

    comparison_ax.set_title(
        "Model Accuracy Comparison"
    )

    for bar, value in zip(
        bars,
        accuracy_values
    ):

        comparison_ax.text(
            bar.get_x()
            + bar.get_width() / 2,

            value + 1,

            f"{value:.2f}%",

            ha="center"
        )

    plt.tight_layout()

    return {

        "xgb_name":
            xgb_name,

        "rf_name":
            rf_name,

        "cnn_name":
            cnn_name,

        "severity":
            severity,

        "affected_percentage":
            affected_percentage,

        "severity_fig":
            severity_fig,

        "comparison_fig":
            comparison_fig,

        "tips":
            MANAGEMENT_TIPS.get(
                xgb_name,
                []
            )
    }


# ============================================================
# SESSION STATE
# ============================================================

if "page" not in st.session_state:

    st.session_state.page = "home"


if "results" not in st.session_state:

    st.session_state.results = None


if "models" not in st.session_state:

    st.session_state.models = None


# ============================================================
# TOP BANNER (shown on every page)
# ============================================================

st.markdown(
    """
    <div class="top-banner">
        <div class="main-title">🌾 Paddy Leaf Fungal Disease Detection</div>
        <div class="subtitle">
            Machine Learning based detection using VANDER features, XGBoost, Random Forest and CNN
        </div>
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# HOME PAGE
# ============================================================

if st.session_state.page == "home":

    with st.container(key="home_card"):

        st.write(
            "Upload an image of a paddy leaf to detect "
            "the possible disease."
        )

        uploaded_file = st.file_uploader(
            "📸 Upload Paddy Leaf Image",
            type=[
                "jpg",
                "jpeg",
                "png"
            ]
        )

        if uploaded_file is not None:

            image = Image.open(
                uploaded_file
            ).convert("RGB")

            st.image(
                image,
                caption="Uploaded Paddy Leaf",
                use_container_width=True
            )

            st.success(
                "Image uploaded successfully."
            )

            detect_button = st.button(
                "🔍 Detect Disease",
                use_container_width=True
            )

            if detect_button:

                # =================================================
                # LOAD SAVED MODELS (only once per session)
                # =================================================

                try:

                    if st.session_state.models is None:

                        with st.spinner(
                            "🌿 Loading the disease detection models..."
                        ):

                            st.session_state.models = (
                                load_models()
                            )

                    (
                        rf_model,
                        xgb_model,
                        cnn_model,
                        accuracies
                    ) = st.session_state.models

                    # =================================================
                    # PREDICTION
                    # =================================================

                    with st.spinner(
                        "🔍 Analysing the paddy leaf..."
                    ):

                        results = predict_all_models(
                            image,
                            rf_model,
                            xgb_model,
                            cnn_model,
                            accuracies
                        )

                    st.session_state.results = results

                    st.session_state.page = "results"

                    st.rerun()

                except Exception as error:

                    st.error(
                        "❌ Something went wrong while "
                        "training or predicting."
                    )

                    st.exception(
                        error
                    )

        else:

            st.info(
                "Please upload a JPG, JPEG or PNG "
                "paddy leaf image."
            )


# ============================================================
# RESULTS PAGE
# ============================================================

elif st.session_state.page == "results":

    results = st.session_state.results

    with st.container(key="results_card"):

        # --------------------------------------------------------
        # Predictions (single markdown call = one real box, no gaps)
        # --------------------------------------------------------

        st.markdown(
            f"""
            <div class='result-box'>
                <h3>🤖 Model Predictions</h3>
                <p>🟢 <b>VANDER + XGBoost:</b> {results['xgb_name']}</p>
                <p>🔵 <b>CNN:</b> {results['cnn_name']}</p>
                <p>🟠 <b>Random Forest:</b> {results['rf_name']}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        # --------------------------------------------------------
        # Severity
        # --------------------------------------------------------

        st.subheader(
            "🌡 Disease Severity"
        )

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Severity Level",
                results["severity"]
            )

        with col2:

            st.metric(
                "Affected Area",
                f"{results['affected_percentage']}%"
            )

        st.pyplot(
            results["severity_fig"]
        )

        # --------------------------------------------------------
        # Model comparison
        # --------------------------------------------------------

        st.subheader(
            "📊 Model Accuracy Comparison"
        )

        st.pyplot(
            results["comparison_fig"]
        )

        # --------------------------------------------------------
        # Buttons
        # --------------------------------------------------------

        col1, col2 = st.columns(2)

        with col1:

            if st.button(
                "🌱 View Management Measures",
                use_container_width=True
            ):

                st.session_state.page = "measures"

                st.rerun()

        with col2:

            if st.button(
                "⬅️ Back to Home",
                use_container_width=True
            ):

                st.session_state.page = "home"

                st.rerun()


# ============================================================
# MEASURES PAGE
# ============================================================

elif st.session_state.page == "measures":

    results = st.session_state.results

    with st.container(key="measures_card"):

        st.markdown(
            "## 🧾 Disease Management Measures"
        )

        st.write(
            "Recommended measures based on "
            "the VANDER + XGBoost prediction:"
        )

        st.subheader(
            f"Detected Disease: {results['xgb_name']}"
        )

        tips_html = "".join(
            f"<p>• {tip}</p>"
            for tip in results["tips"]
        )

        st.markdown(
            f"""
            <div class='result-box'>
                {tips_html}
            </div>
            """,
            unsafe_allow_html=True
        )

        st.warning(
            "These recommendations are general management "
            "guidelines. For field-level treatment, consult "
            "a qualified agricultural expert."
        )

        if st.button(
            "🏠 Back to Home",
            use_container_width=True
        ):

            st.session_state.page = "home"

            st.rerun()
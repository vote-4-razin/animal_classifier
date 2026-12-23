import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Animal Classifier",
    page_icon="🐾",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
    .stApp {
        background-color: #ffffff;
        color: #000000;
    }

    header {
        background-color: #ffffff !important;
    }

    h1, h2, h3, p, label, span, div {
        color: #000000;
    }

    .main-title {
        font-size: 34px;
        font-weight: 800;
        color: #000000;
        margin-bottom: 4px;
    }

    .subtitle {
        font-size: 16px;
        color: #666666;
        margin-bottom: 25px;
    }

    .section-title {
        font-size: 20px;
        font-weight: 700;
        color: #000000;
        margin-bottom: 12px;
    }

    .prediction {
        font-size: 64px;
        font-weight: 800;
        color: #000000;
        margin-top: 35px;
        margin-bottom: 8px;
    }

    .confidence {
        font-size: 17px;
        color: #666666;
        margin-bottom: 30px;
    }

    .top-prediction {
        font-size: 16px;
        color: #333333;
        margin: 9px 0;
    }

    [data-testid="stFileUploader"] {
        background: #f5f5f5;
        border: 1px solid #dddddd;
        border-radius: 10px;
        padding: 12px;
    }

    [data-testid="stImage"] img {
        border-radius: 10px;
    }

    .stButton button {
        background-color: #222222;
        color: white;
        border-radius: 8px;
        border: none;
    }

    .stButton button:hover {
        background-color: #444444;
        color: white;
    }

    footer {
        visibility: hidden;
    }
</style>
""", unsafe_allow_html=True)


# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    interpreter = tf.lite.Interpreter(
        model_path="animal_model.tflite"
    )
    interpreter.allocate_tensors()

    with open("class_names.json", "r") as f:
        class_names = json.load(f)

    return (
        interpreter,
        interpreter.get_input_details(),
        interpreter.get_output_details(),
        class_names
    )


interpreter, input_details, output_details, class_names = load_model()


# ---------------- CLASS MAPPING ----------------
animal_names = {
    "cane": "Dog",
    "cavallo": "Horse",
    "elefante": "Elephant",
    "farfalla": "Butterfly",
    "gallina": "Chicken",
    "gatto": "Cat",
    "mucca": "Cow",
    "pecora": "Sheep",
    "ragno": "Spider",
    "scoiattolo": "Squirrel"
}


# ---------------- HEADER ----------------
st.markdown(
    '<div class="main-title">🐾 Animal Classifier</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Upload an animal photograph to identify it.</div>',
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Upload Image",
    type=["jpg", "jpeg", "png"]
)


# ---------------- IMAGE AND RESULT ----------------
if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    left, right = st.columns([1, 1], gap="large")

    # LEFT: UPLOADED IMAGE
    with left:
        st.markdown(
            '<div class="section-title">Uploaded Image</div>',
            unsafe_allow_html=True
        )

        st.image(image, use_container_width=True)

    # RIGHT: PREDICTION
    with right:
        st.markdown(
            '<div class="section-title">Prediction Result</div>',
            unsafe_allow_html=True
        )

        # Preprocess image
        resized = image.resize((224, 224))

        image_array = np.array(
            resized,
            dtype=np.float32
        )

        image_array = np.expand_dims(image_array, axis=0)

        # Run prediction
        interpreter.set_tensor(
            input_details[0]["index"],
            image_array
        )

        interpreter.invoke()

        predictions = interpreter.get_tensor(
            output_details[0]["index"]
        )[0]

        # Top 3 predictions
        top_indices = np.argsort(predictions)[::-1][:3]

        best_index = top_indices[0]
        predicted_class = class_names[best_index]

        animal = animal_names.get(
            predicted_class,
            predicted_class.capitalize()
        )

        confidence = float(predictions[best_index]) * 100

        # Main output: animal name only
        st.markdown(
            f'<div class="prediction">{animal}</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            f'<div class="confidence">Confidence: {confidence:.2f}%</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="section-title">Top 3 Predictions</div>',
            unsafe_allow_html=True
        )

        for index in top_indices:
            class_name = class_names[index]
            label = animal_names.get(
                class_name,
                class_name.capitalize()
            )

            percentage = float(predictions[index]) * 100

            st.markdown(
                f'<div class="top-prediction">'
                f'<b>{label}</b> — {percentage:.2f}%'
                f'</div>',
                unsafe_allow_html=True
            )


# ---------------- FOOTER ----------------
st.markdown("""
<hr style="border: 1px solid #eeeeee; margin-top: 45px;">
<p style="text-align:center; color:#777777; font-size:13px;">
Animal Classifier | TensorFlow Lite + MobileNetV2
</p>
""", unsafe_allow_html=True)

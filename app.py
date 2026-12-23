
import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image

st.set_page_config(
    page_title="Animal Classifier",
    page_icon="🐾",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ---------------- CSS ----------------
st.markdown("""
<style>
:root {
    color-scheme: light;
}

.stApp {
    background: #ffffff;
    color: #171717;
}

header[data-testid="stHeader"] {
    background: #ffffff;
}

.block-container {
    max-width: 1050px;
    padding: 1rem 1.5rem 0.5rem;
}

h1, h2, h3, p, label {
    color: #171717;
}

.main-title {
    font-size: clamp(24px, 3vw, 31px);
    font-weight: 800;
    letter-spacing: -1px;
    margin-bottom: 2px;
}

.subtitle {
    color: #777777;
    font-size: 13px;
    margin-bottom: 15px;
}

.section-title {
    font-size: 14px;
    font-weight: 750;
    margin-bottom: 9px;
    color: #222222;
}

.panel {
    background: #ffffff;
    border: 1px solid #e5e5e5;
    border-radius: 13px;
    padding: 15px;
    min-height: 330px;
}

[data-testid="stFileUploader"] {
    background: #f5f5f5;
    border: 1px solid #e6e6e6;
    border-radius: 10px;
    padding: 8px;
}

[data-testid="stImage"] {
    display: flex;
    justify-content: center;
    align-items: center;
}

[data-testid="stImage"] img {
    max-height: 235px;
    width: auto;
    max-width: 100%;
    object-fit: contain;
    border-radius: 9px;
}

.prediction {
    font-size: clamp(36px, 5vw, 55px);
    line-height: 1.1;
    font-weight: 850;
    letter-spacing: -2px;
    color: #111111;
    margin: 14px 0 5px;
    overflow-wrap: anywhere;
}

.confidence {
    font-size: 13px;
    color: #666666;
    margin-bottom: 20px;
}

.top-title {
    font-size: 13px;
    font-weight: 750;
    margin-bottom: 10px;
    color: #222222;
}

.top-prediction {
    font-size: 13px;
    color: #333333;
    padding: 7px 0;
    border-bottom: 1px solid #eeeeee;
}

.stButton > button {
    background: #202020;
    color: #ffffff;
    border: none;
    border-radius: 8px;
    min-height: 39px;
    font-weight: 650;
    width: 100%;
}

.stButton > button:hover {
    background: #444444;
    color: #ffffff;
}

div[data-testid="stAlert"] {
    background: #f5f5f5;
    color: #222222;
    border: 1px solid #e5e5e5;
}

.footer {
    text-align: center;
    color: #999999;
    font-size: 11px;
    margin-top: 12px;
}

@media (max-width: 700px) {
    .block-container {
        padding: 0.7rem 0.8rem 0.4rem;
    }

    .panel {
        min-height: auto;
        padding: 12px;
    }

    [data-testid="stImage"] img {
        max-height: 190px;
    }

    .prediction {
        font-size: 40px;
    }

    .confidence {
        margin-bottom: 12px;
    }

    .stHorizontalBlock {
        flex-wrap: wrap !important;
        gap: 10px !important;
    }

    .stHorizontalBlock > div {
        min-width: 100% !important;
        flex: 1 1 100% !important;
    }
}

@media (max-height: 760px) and (min-width: 701px) {
    .block-container {
        padding-top: 0.5rem;
    }

    .panel {
        min-height: 285px;
        padding: 12px;
    }

    [data-testid="stImage"] img {
        max-height: 190px;
    }
}

footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)

# ---------------- LABELS ----------------
ANIMAL_NAMES = {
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

# ---------------- MODEL ----------------
@st.cache_resource
def load_model():
    interpreter = tf.lite.Interpreter(
        model_path="animal_model.tflite"
    )
    interpreter.allocate_tensors()
    return interpreter

@st.cache_data
def load_labels():
    with open("class_names.json", "r", encoding="utf-8") as f:
        return json.load(f)

try:
    interpreter = load_model()
    class_names = load_labels()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()

# ---------------- HEADER ----------------
st.markdown(
    '<div class="main-title">🐾 Animal Classifier</div>'
    '<div class="subtitle">Upload an animal photograph to identify it.</div>',
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Upload Image",
    type=["jpg", "jpeg", "png", "webp"],
    label_visibility="visible"
)

# ---------------- MAIN CONTENT ----------------
if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    left, right = st.columns([1, 1], gap="medium")

    with left:
        st.markdown(
            '<div class="section-title">Uploaded Image</div>',
            unsafe_allow_html=True
        )
        st.image(image, width=300)

    with right:
        st.markdown(
            '<div class="section-title">Prediction Result</div>',
            unsafe_allow_html=True
        )

        try:
            resized = image.resize((224, 224))
            image_array = np.array(
                resized, dtype=np.float32
            )[None, ...]

            if input_details[0]["dtype"] == np.uint8:
                scale, zero_point = input_details[0]["quantization"]
                image_array = (
                    image_array / scale + zero_point
                ).astype(np.uint8)

            elif input_details[0]["dtype"] == np.int8:
                scale, zero_point = input_details[0]["quantization"]
                image_array = (
                    image_array / scale + zero_point
                ).astype(np.int8)

            interpreter.set_tensor(
                input_details[0]["index"],
                image_array
            )
            interpreter.invoke()

            predictions = interpreter.get_tensor(
                output_details[0]["index"]
            )[0]

            top_indices = np.argsort(predictions)[::-1][:3]
            best_index = int(top_indices[0])

            def get_animal(index):
                label = class_names[index]
                if isinstance(label, dict):
                    label = label.get("name", str(label))
                return ANIMAL_NAMES.get(
                    str(label).lower(),
                    str(label).capitalize()
                )

            animal = get_animal(best_index)
            confidence = float(predictions[best_index]) * 100

            st.markdown(
                f'<div class="prediction">{animal}</div>',
                unsafe_allow_html=True
            )

            st.markdown(
                f'<div class="confidence">Confidence: {confidence:.2f}%</div>',
                unsafe_allow_html=True
            )

            st.markdown(
                '<div class="top-title">Top 3 Predictions</div>',
                unsafe_allow_html=True
            )

            for index in top_indices:
                label = get_animal(int(index))
                percentage = float(predictions[index]) * 100

                st.markdown(
                    f'<div class="top-prediction">'
                    f'<b>{label}</b> — {percentage:.2f}%'
                    f'</div>',
                    unsafe_allow_html=True
                )

        except Exception as e:
            st.error(f"Prediction failed: {e}")

else:
    st.markdown(
        '<div class="panel">'
        '<div class="section-title">Prediction Result</div>'
        '<p style="color:#888;font-size:13px;">'
        'Upload an animal photograph to see its prediction here.'
        '</p></div>',
        unsafe_allow_html=True
    )

st.markdown(
    '<div class="footer">Animal recognition powered by TensorFlow Lite</div>',
    unsafe_allow_html=True
)

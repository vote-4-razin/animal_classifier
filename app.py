
import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Animal Classifier",
    page_icon="🐾",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --------------------------------------------------
# WHITE-GREY THEME
# --------------------------------------------------

st.markdown("""
<style>

/* Global */
:root {
    color-scheme: light;
}

.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
section.main {
    background: #ffffff !important;
    color: #111111 !important;
}

header[data-testid="stHeader"] {
    background: #ffffff !important;
}

.block-container {
    max-width: 1050px;
    padding: 1rem 1.5rem 0.5rem;
}

/* Text */
h1, h2, h3, p, label, span {
    color: #171717;
}

.main-title {
    font-size: clamp(25px, 3vw, 32px);
    font-weight: 800;
    letter-spacing: -1px;
    color: #111111;
    margin-bottom: 2px;
}

.subtitle {
    font-size: 13px;
    color: #777777;
    margin-bottom: 17px;
}

.section-title {
    font-size: 14px;
    font-weight: 750;
    color: #222222;
    margin-bottom: 10px;
}

/* Panels */
.panel {
    background: #ffffff;
    border: 1px solid #e4e4e4;
    border-radius: 13px;
    padding: 15px;
    min-height: 300px;
}

/* FILE UPLOADER */
[data-testid="stFileUploader"] {
    background: #f3f3f3 !important;
    color: #111111 !important;
    border: 1px solid #dddddd !important;
    border-radius: 11px !important;
    padding: 10px !important;
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
}

[data-testid="stFileUploader"]:hover {
    border-color: #999999 !important;
    box-shadow: 0 3px 12px rgba(0,0,0,0.05);
}

[data-testid="stFileUploader"] section {
    background: #f3f3f3 !important;
    color: #111111 !important;
    border: none !important;
}

[data-testid="stFileUploader"] div,
[data-testid="stFileUploader"] span,
[data-testid="stFileUploader"] small,
[data-testid="stFileUploader"] label {
    color: #111111 !important;
}

[data-testid="stFileUploader"] button {
    background: #ffffff !important;
    color: #111111 !important;
    border: 1px solid #cccccc !important;
    border-radius: 7px !important;
    font-weight: 600 !important;
    transition: all 0.2s ease !important;
}

[data-testid="stFileUploader"] button:hover {
    background: #eaeaea !important;
    color: #111111 !important;
    border-color: #999999 !important;
    transform: translateY(-1px);
}

/* Uploaded file details */
[data-testid="stFileUploaderFile"] {
    background: #ffffff !important;
    border: 1px solid #dddddd !important;
    border-radius: 8px !important;
}

[data-testid="stFileUploaderFile"] * {
    color: #111111 !important;
}

/* Image preview */
[data-testid="stImage"] {
    display: flex;
    justify-content: center;
    align-items: center;
}

[data-testid="stImage"] img {
    max-height: 225px;
    max-width: 100%;
    width: auto;
    object-fit: contain;
    border-radius: 9px;
}

/* Prediction */
.prediction {
    font-size: clamp(38px, 5vw, 56px);
    line-height: 1.1;
    font-weight: 850;
    letter-spacing: -2px;
    color: #111111;
    margin: 15px 0 5px;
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
    color: #222222;
    margin-bottom: 10px;
}

.top-prediction {
    font-size: 13px;
    color: #333333;
    padding: 8px 0;
    border-bottom: 1px solid #eeeeee;
}

/* Interactive Buttons */
.stButton > button {
    background: #222222 !important;
    color: #ffffff !important;
    border: 1px solid #222222 !important;
    border-radius: 8px !important;
    min-height: 39px;
    font-weight: 650;
    width: 100%;
    transition: all 0.2s ease-in-out !important;
    box-shadow: none !important;
}

.stButton > button:hover {
    background: #444444 !important;
    color: #ffffff !important;
    border-color: #444444 !important;
    transform: translateY(-2px);
    box-shadow: 0 4px 10px rgba(0,0,0,0.12) !important;
}

.stButton > button:active {
    transform: scale(0.98);
    box-shadow: none !important;
}

.stButton > button:focus-visible {
    outline: 2px solid #777777 !important;
    outline-offset: 3px !important;
}

.stButton > button:disabled {
    background: #eeeeee !important;
    color: #999999 !important;
    border-color: #dddddd !important;
    transform: none !important;
    box-shadow: none !important;
    cursor: not-allowed !important;
}

/* Messages */
[data-testid="stAlert"] {
    background: #f5f5f5 !important;
    color: #222222 !important;
    border: 1px solid #e5e5e5 !important;
}

[data-testid="stAlert"] p {
    color: #222222 !important;
}

/* Footer */
.footer {
    text-align: center;
    color: #999999;
    font-size: 11px;
    margin-top: 13px;
}

footer {
    visibility: hidden;
}

/* Mobile */
@media (max-width: 700px) {

    .block-container {
        padding: 0.7rem 0.8rem 0.5rem;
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
        gap: 12px !important;
    }

    .stHorizontalBlock > div {
        min-width: 100% !important;
        flex: 1 1 100% !important;
    }
}

/* Short desktop screens */
@media (max-height: 760px) and (min-width: 701px) {

    .block-container {
        padding-top: 0.5rem;
    }

    .panel {
        min-height: 270px;
        padding: 12px;
    }

    [data-testid="stImage"] img {
        max-height: 180px;
    }
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# ANIMAL LABELS
# --------------------------------------------------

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


# --------------------------------------------------
# LOAD TFLITE MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():

    interpreter = tf.lite.Interpreter(
        model_path="animal_model.tflite"
    )

    interpreter.allocate_tensors()

    return interpreter


@st.cache_data
def load_labels():

    with open(
        "class_names.json",
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


try:

    interpreter = load_model()
    class_names = load_labels()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

except Exception as e:

    st.error(f"Model loading failed: {e}")
    st.stop()


# --------------------------------------------------
# IMAGE UPLOAD
# --------------------------------------------------

def clear_uploaded_image():
    st.session_state["animal_upload"] = None


uploaded_file = st.file_uploader(
    "Upload Image",
    type=["jpg", "jpeg", "png", "webp"],
    label_visibility="visible",
    key="animal_upload"
)

st.button(
    "↻ Clear Image",
    on_click=clear_uploaded_image,
    disabled=uploaded_file is None,
    use_container_width=True
)


# --------------------------------------------------
# PREDICTION FUNCTION
# --------------------------------------------------

def get_animal(index):

    label = class_names[index]

    if isinstance(label, dict):
        label = label.get("name", str(label))

    return ANIMAL_NAMES.get(
        str(label).lower(),
        str(label).capitalize()
    )


def predict_animal(image):

    resized = image.resize((224, 224))

    image_array = np.array(
        resized,
        dtype=np.float32
    )[None, ...]

    input_dtype = input_details[0]["dtype"]

    if input_dtype == np.uint8:

        scale, zero_point = input_details[0]["quantization"]

        if scale > 0:
            image_array = (
                image_array / scale + zero_point
            ).astype(np.uint8)
        else:
            image_array = image_array.astype(np.uint8)

    elif input_dtype == np.int8:

        scale, zero_point = input_details[0]["quantization"]

        if scale > 0:
            image_array = (
                image_array / scale + zero_point
            ).astype(np.int8)
        else:
            image_array = image_array.astype(np.int8)

    interpreter.set_tensor(
        input_details[0]["index"],
        image_array
    )

    interpreter.invoke()

    predictions = interpreter.get_tensor(
        output_details[0]["index"]
    )[0]

    return predictions


# --------------------------------------------------
# MAIN INTERFACE
# --------------------------------------------------

if uploaded_file is not None:

    try:

        image = Image.open(uploaded_file).convert("RGB")

        left, right = st.columns(
            [1, 1],
            gap="medium"
        )

        # IMAGE PANEL
        with left:

            st.markdown(
                '<div class="section-title">Uploaded Image</div>',
                unsafe_allow_html=True
            )

            st.image(
                image,
                width=280
            )

        # RESULT PANEL
        with right:

            st.markdown(
                '<div class="section-title">Prediction Result</div>',
                unsafe_allow_html=True
            )

            predictions = predict_animal(image)

            top_indices = np.argsort(
                predictions
            )[::-1][:3]

            best_index = int(top_indices[0])

            animal = get_animal(best_index)

            confidence = (
                float(predictions[best_index]) * 100
            )

            st.markdown(
                f'<div class="prediction">{animal}</div>',
                unsafe_allow_html=True
            )

            st.markdown(
                f'<div class="confidence">'
                f'Confidence: {confidence:.2f}%'
                f'</div>',
                unsafe_allow_html=True
            )

            st.markdown(
                '<div class="top-title">Top 3 Predictions</div>',
                unsafe_allow_html=True
            )

            for index in top_indices:

                label = get_animal(int(index))

                percentage = (
                    float(predictions[index]) * 100
                )

                st.markdown(
                    f'<div class="top-prediction">'
                    f'<b>{label}</b> - {percentage:.2f}%'
                    f'</div>',
                    unsafe_allow_html=True
                )

    except Exception as e:

        st.error(f"Prediction failed: {e}")

else:

    st.markdown("""
    <div class="panel">
        <div class="section-title">Prediction Result</div>
        <p style="color:#777777;font-size:13px;">
            Upload an animal photograph to see the prediction here.
        </p>
    </div>
    """, unsafe_allow_html=True)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("""
<div class="footer">
Animal recognition powered by TensorFlow Lite
</div>
""", unsafe_allow_html=True)

import streamlit as st
import numpy as np
import tensorflow as tf
import cv2

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.preprocessing import StandardScaler

# ===============================
# CONFIG
# ===============================
IMG_SIZE = 224
MAX_LEN = 50
MAX_WORDS = 2000

st.set_page_config(
    page_title="PCOS Multimodal AI",
    page_icon="🩺",
    layout="centered"
)

# ===============================
# LOAD MODEL
# ===============================
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("pcos_multimodal_model.h5")

model = load_model()

# ===============================
# TOKENIZER (same logic as training)
# ===============================
tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")
tokenizer.fit_on_texts([
    "irregular menstrual cycles weight gain acne excess facial hair darkened skin patches",
    "regular periods and no noticeable hormonal symptoms"
])

# ===============================
# SCALER (same logic as training)
# ===============================
scaler = StandardScaler()
scaler.fit(np.array([
    [25, 22, 30, 10, 5, 2.0, 10],
    [30, 30, 45, 15, 6, 2.5, 20]
]))

# ===============================
# UI
# ===============================
st.title("🩺 PCOS Multimodal Prediction System")
st.write("⚠️ All inputs must be manually entered by the user")

# -------------------------------
# IMAGE INPUT (MANDATORY)
# -------------------------------
uploaded_file = st.file_uploader(
    "Upload Ultrasound Image *",
    type=["jpg", "png", "jpeg"]
)

# -------------------------------
# USER-DEFINED NUMERICAL INPUTS
# -------------------------------
st.subheader("Clinical Details (Type all values)")

age = st.text_input("Age *")
bmi = st.text_input("BMI *")
cycle_length = st.text_input("Cycle Length (days) *")
lh = st.text_input("LH Level *")
fsh = st.text_input("FSH Level *")
insulin = st.text_input("Insulin Level *")

# -------------------------------
# TEXT INPUT (MANDATORY)
# -------------------------------
st.subheader("Symptoms Description *")

symptom_text = st.text_area(
    "Describe symptoms",
    placeholder="User must type symptoms"
)

# ===============================
# PREDICTION
# ===============================
if st.button("🔍 Predict PCOS"):

    # -------- BASIC VALIDATION --------
    if uploaded_file is None:
        st.error("❌ Ultrasound image is required")
        st.stop()

    if symptom_text.strip() == "":
        st.error("❌ Symptoms description is required")
        st.stop()

    # -------- NUMERICAL VALIDATION --------
    try:
        age = int(age)
        bmi = float(bmi)
        cycle_length = int(cycle_length)
        lh = float(lh)
        fsh = float(fsh)
        insulin = float(insulin)
    except:
        st.error("❌ Please enter valid numerical values in all clinical fields")
        st.stop()

    # -------- RANGE CHECK (OPTIONAL BUT SAFE) --------
    if not (18 <= age <= 45):
        st.error("❌ Age must be between 18 and 45")
        st.stop()

    # -------- IMAGE PREPROCESS --------
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=0)

    # -------- TABULAR PREPROCESS --------
    lh_fsh_ratio = round(lh / fsh, 2)

    tab = np.array([[
        age,
        bmi,
        cycle_length,
        lh,
        fsh,
        lh_fsh_ratio,
        insulin
    ]])
    tab = scaler.transform(tab)

    # -------- TEXT PREPROCESS --------
    seq = tokenizer.texts_to_sequences([symptom_text])
    text = pad_sequences(seq, maxlen=MAX_LEN)

    # -------- MODEL PREDICTION --------
    pred = model.predict([img, tab, text], verbose=0)[0][0]

    # ===============================
    # OUTPUT
    # ===============================
    st.subheader("🧠 Prediction Result")

    if pred >= 0.5:
        st.error(f"⚠️ PCOS Detected (Confidence: {pred*100:.2f}%)")
    else:
        st.success(f"✅ No PCOS Detected (Confidence: {(1-pred)*100:.2f}%)")

    st.progress(int(pred * 100))

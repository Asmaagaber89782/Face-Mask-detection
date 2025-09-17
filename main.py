import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image

# Load model once
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("myModel.keras", compile=False)
    return model

model = load_model()

# Streamlit UI
st.title("😷 Mask Detection App")
st.write("Upload an image and the model will detect if the person is wearing a mask or not.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Show uploaded image
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption="Uploaded Image", use_container_width=True)

    # Preprocess image
    img_resized = img.resize((224, 224))  # adjust size to your model input
    img_array = np.array(img_resized)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0  # normalize if trained that way

    # Prediction
    prediction = model.predict(img_array)
    pred_class = 0 if prediction[0] < 0.5 else 1

    # Show result
    if pred_class == 1:
        st.success("✅ Mask Detected")
    else:
        st.error("❌ No Mask Detected")

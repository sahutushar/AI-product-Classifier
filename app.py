import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import json

st.set_page_config(page_title="Smart Retail Product Classifier", layout="centered")

# Load model
model = tf.keras.models.load_model("model/retail_model.h5")

# Load labels
with open("model/labels.json", "r") as f:
    class_names = json.load(f)

st.title("🛒 Smart Retail Product Classifier")
st.write("Upload a product image to identify the product")

uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, width=300)

    img = image.resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)
    index = np.argmax(prediction)
    label = class_names[index]
    confidence = np.max(prediction) * 100

    if confidence < 40:
        st.error("❌ Product not recognized. Please upload a grocery item image.")
    else:
        st.success(f"🛍️ Product Name: **{label}**")
        st.info(f"🎯 Confidence: **{confidence:.2f}%**")

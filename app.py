import os
import streamlit as st
from PIL import Image

st.set_page_config(page_title="Image Classifier (CNN)", layout="centered", page_icon="🖼️")

st.title("🖼️ Image Classifier (CNN)")
st.markdown("Upload an image and classify it using a trained CNN model.")

model_exists = os.path.exists("cnn_model.h5")
classes_exist = os.path.exists("class_names.json")
history_exists = os.path.exists("training_history.png")

if not model_exists or not classes_exist:
    st.warning("Model files not found. Please run `python train.py` first.")
    st.stop()

from predict import predict_image
from utils import save_uploaded_file

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    img = Image.open(uploaded_file)
    st.image(img, caption="Uploaded Image", use_container_width=True)

    file_path = save_uploaded_file(uploaded_file)

    if st.button("Predict", use_container_width=True):
        result = predict_image(file_path)

        st.success(f"Predicted Class: {result['label']}")
        st.info(f"Confidence: {result['confidence']:.2%}")

        st.subheader("All Class Probabilities")
        sorted_scores = dict(
            sorted(result["all_scores"].items(), key=lambda x: x[1], reverse=True)
        )
        st.bar_chart(sorted_scores)

if history_exists:
    st.markdown("---")
    st.subheader("Training History")
    st.image("training_history.png", caption="Model Accuracy and Loss")
import streamlit as st
import requests
from PIL import Image

# App UI

st.title('Image Classifier')
st.write("Upload your Image Below for the prediction.")


st.title("Image Classifier with FastAPI Backend and Streamlit Frontend")

uploaded_file = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image")

    if st.button("Predict"):
        try:
            # Send image to FastAPI
            files = {"file": uploaded_file.getvalue()}
            response = requests.post("http://127.0.0.1:8000/predict/", files=files)

            if response.status_code == 200:
                prediction = response.json()["Predicted_Class"]
                st.success(f"Predicted Class: {prediction}")
            else:
                st.error(f"Error: {response.json()}")

        except Exception as e:
            st.error(f"Couldnot connect with the backend: {e}")

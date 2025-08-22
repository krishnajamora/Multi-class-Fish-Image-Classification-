# app.py

import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image

# Load your trained model (make sure the file is in the same folder or provide full path)
model = load_model("fish_classifier_vgg16.h5")

# Replace with your actual class labels as a list, e.g.,
class_names = ['class1', 'class2', 'class3', 'class4']  # update with your dataset classes

st.title("Fish Image Classifier")
st.write("Upload a fish image, and the app will classify its species.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display the uploaded image
    img = Image.open(uploaded_file)
    st.image(img, caption='Uploaded Image', use_column_width=True)

    # Preprocess the image for your model
    img = img.resize((128, 128))  # make sure size matches your model input
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)  # batch dimension

    # Predict fish class
    prediction = model.predict(img_array)
    predicted_class = class_names[np.argmax(prediction)]
    confidence = np.max(prediction)

    st.write(f"Predicted Fish Species: **{predicted_class}**")
    st.write(f"Confidence: {confidence:.2%}")

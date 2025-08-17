
import streamlit as st
import numpy as np
from keras.preprocessing import image
from keras.models import load_model
from PIL import Image

# Load the trained model
saved_model = load_model("my_brain_tumor_cnn_model.h5")

# Streamlit UI
st.title("🧠 Brain Tumor Detection")
st.write("Upload a brain MRI image, and the model will predict whether it shows a brain tumor or not.")

# File uploader
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display uploaded image
    img = Image.open(uploaded_file)
    st.image(img, caption="Uploaded Image 🖼️", width=300)
    
    # Preprocess the image
    img = img.resize((240, 240))
    img_array = np.asarray(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    # Prediction button
    if st.button("Predict 🧪"):
        output = saved_model.predict(img_array)
        
        # Assuming model output is [no_tumor_prob, tumor_prob]
        if output[0][0] > output[0][1]:
            st.success("✅ No Brain Tumor Detected")
        else:
            st.error("⚠️ Brain Tumor Detected")

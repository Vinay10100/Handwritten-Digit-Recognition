import tensorflow as tf
from PIL import Image, ImageOps
import numpy as np
import streamlit as st
from streamlit_drawable_canvas import st_canvas


# App
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("model/handwritten.h5", compile=False)


def predictDigit(image):
    image = ImageOps.grayscale(image)
    img = image.resize((28, 28))
    img = np.array(img, dtype='float32') / 255
    img = img.reshape((1, 28, 28, 1))
    pred = load_model().predict(img)
    return np.argmax(pred[0])


# Streamlit
st.set_page_config(page_title='Handwritten Digit Recognition', layout='wide')
st.title('Handwritten Digit Recognition')
st.subheader("Draw the digit on canvas and click on 'Predict Now'")

# Add canvas component
stroke_width = st.slider('Select Stroke Width', 1, 30, 15)

canvas_result = st_canvas(
    fill_color="rgba(255, 165, 0, 0.3)",  # Fixed fill color with some opacity
    stroke_width=stroke_width,
    stroke_color='#FFFFFF',  # White pen
    background_color='#000000',  # Black background
    height=200,
    width=200,
    key="canvas",
)

# Add "Predict Now" button
if st.button('Predict Now'):
    if canvas_result.image_data is not None:
        input_image = Image.fromarray(canvas_result.image_data.astype('uint8'), 'RGBA')
        res = predictDigit(input_image)
        st.header('Predicted Digit: ' + str(res))
    else:
        st.header('Please draw a digit on the canvas.')

# Add sidebar
st.sidebar.title("About")
st.sidebar.text("Created by Vinay Uniyal")
st.sidebar.text("GitHub Repository")
st.sidebar.write("[GitHub Repo Link](https://github.com/Vinay10100/Handwritten-Digit-Recognition)")

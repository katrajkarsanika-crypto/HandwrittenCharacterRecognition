
import streamlit as st
import numpy as np
from PIL import Image, ImageOps
from streamlit_drawable_canvas import st_canvas
import tensorflow as tf

# Page settings
st.set_page_config(
    page_title="Handwritten Digit Recognition",
    page_icon="✍️",
    layout="centered"
)

st.title("✍️ Handwritten Digit Recognition")
st.write("Draw a digit from 0 to 9 in the white box below.")

# Load trained model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("handwritten_digit_model.keras")

try:
    model = load_model()
except Exception as e:
    st.error("Model file not found or could not be loaded.")
    st.info("Keep handwritten_digit_model.keras in the same folder as app.py.")
    st.stop()

# Drawing canvas
canvas_result = st_canvas(
    fill_color="rgba(255, 255, 255, 1)",
    stroke_width=18,
    stroke_color="#000000",
    background_color="#FFFFFF",
    height=280,
    width=280,
    drawing_mode="freedraw",
    key="canvas",
)

# Prediction button
if st.button("Predict Digit"):
    if canvas_result.image_data is not None:

        img = canvas_result.image_data

        # Convert to grayscale
        image = Image.fromarray(img.astype("uint8")).convert("L")

        # Invert: black background, white digit
        image = ImageOps.invert(image)

        # Find digit boundaries
        bbox = image.getbbox()

        if bbox is None:
            st.warning("Please draw a digit first!")
        else:
            image = image.crop(bbox)

            # Resize while maintaining aspect ratio
            image.thumbnail((20, 20))

            # Place digit in 28x28 image
            new_image = Image.new("L", (28, 28), 0)
            x = (28 - image.width) // 2
            y = (28 - image.height) // 2
            new_image.paste(image, (x, y))

            # Normalize
            img_array = np.array(new_image) / 255.0
            img_array = img_array.reshape(1, 28, 28, 1)

            # Predict
            prediction = model.predict(img_array, verbose=0)
            digit = int(np.argmax(prediction))
            confidence = float(np.max(prediction)) * 100

            st.success(f"Predicted Digit: {digit}")
            st.metric("Confidence", f"{confidence:.2f}%")

            st.image(
                new_image.resize((280, 280)),
                caption="Processed Digit",
                width=200
            )

if st.button("Clear Canvas"):
    st.rerun()

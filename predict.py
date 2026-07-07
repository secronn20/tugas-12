import os
import numpy as np
from PIL import Image

import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.xception import preprocess_input

# ==========================================
# LOAD MODEL
# ==========================================

MODEL_PATH = os.path.join("model", "xception_batik.keras")
LABEL_PATH = os.path.join("model", "labels.txt")

model = load_model(MODEL_PATH)

# ==========================================
# LOAD LABEL
# ==========================================

with open(LABEL_PATH, "r", encoding="utf-8") as f:
    class_names = [line.strip() for line in f.readlines()]

# ==========================================
# PREPROCESS IMAGE
# ==========================================

IMG_SIZE = (299, 299)

def preprocess_image(image_path):

    image = Image.open(image_path).convert("RGB")

    image = image.resize(IMG_SIZE)

    image = np.array(image)

    image = preprocess_input(image)

    image = np.expand_dims(image, axis=0)

    return image


# ==========================================
# PREDICT
# ==========================================

def predict_image(image_path):

    image = preprocess_image(image_path)

    prediction = model.predict(image, verbose=0)

    predicted_index = np.argmax(prediction)

    confidence = float(prediction[0][predicted_index])

    predicted_class = class_names[predicted_index]

    return predicted_class, confidence
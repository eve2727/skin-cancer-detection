# -*- coding: utf-8 -*-
"""
Created on Wed Dec 16 00:53:01 2026

@author: Evelin
"""


import cv2
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from tkinter import Tk, filedialog


# Load trained model
model = tf.keras.models.load_model(
    "skin_cancer_model.keras"
)


# Select an image
root = Tk()
root.withdraw()

image_path = filedialog.askopenfilename(
    title="Select a skin lesion image",
    filetypes=[("Image files", "*.jpg *.jpeg *.png")]
)

root.destroy()

if not image_path:
    print("No image selected.")

else:
    # Read image
    image = cv2.imread(image_path)

    if image is None:
        print("Could not read the image.")

    else:
        # Convert and resize
        image = cv2.cvtColor(
            image, cv2.COLOR_BGR2RGB
        )

        image = cv2.resize(image, (224, 224))

        # Hair removal
        gray = cv2.cvtColor(
            image, cv2.COLOR_RGB2GRAY
        )

        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (9, 9)
        )

        blackhat = cv2.morphologyEx(
            gray, cv2.MORPH_BLACKHAT, kernel
        )

        _, mask = cv2.threshold(
            blackhat, 10, 255, cv2.THRESH_BINARY
        )

        image = cv2.inpaint(
            image, mask, 1, cv2.INPAINT_TELEA
        )

        # Prepare image for model
        processed = image.astype("float32")
        processed = np.expand_dims(processed, axis=0)

        # Predict
        probability = model.predict(processed)[0][0]

        if probability >= 0.5:
            prediction = "Malignant"
        else:
            prediction = "Benign"

        print("Prediction:", prediction)
        print("Model score:", round(float(probability), 4))

        # Display selected image
        plt.imshow(image)
        plt.title("Model prediction: " + prediction)
        plt.axis("off")
        plt.show()

        print(
            "Educational demonstration only. "
            "This prediction is not a medical diagnosis."
        )

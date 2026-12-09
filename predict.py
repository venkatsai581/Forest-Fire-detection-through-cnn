
import tensorflow as tf
import numpy as np
import sys

from tensorflow.keras.preprocessing import image

# Load trained CNN model
model = tf.keras.models.load_model("forest_fire_model.keras")

# Class labels
class_names = ["Fire", "No Fire"]

def predict_forest_fire(image_path):

    # Load image and resize
    img = image.load_img(
        image_path,
        target_size=(200, 200)
    )

    # Convert image into array
    img_array = image.img_to_array(img)

    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    prediction = model.predict(img_array, verbose=0)

    # Sigmoid output represents probability of No Fire
    probability_no_fire = float(prediction[0][0])

    # Determine class
    if probability_no_fire >= 0.5:
        result = "No Fire"
        confidence = probability_no_fire * 100
    else:
        result = "Fire"
        confidence = (1 - probability_no_fire) * 100

    print("\n========== FOREST FIRE DETECTION ==========")
    print("Image:", image_path)
    print("Prediction:", result)
    print("Confidence:", round(confidence, 2), "%")
    print("===========================================")

# Get image path from command line
if len(sys.argv) > 1:
    predict_forest_fire(sys.argv[1])
else:
    print("Usage: python predict.py path_to_image")

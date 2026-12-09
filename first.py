
import os
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras import Sequential
from tensorflow.keras.layers import (
    Conv2D,
    MaxPooling2D,
    Flatten,
    Dense,
    Dropout,
    Rescaling,
    RandomFlip,
    RandomRotation,
    RandomZoom
)

# -----------------------------------
# 1. PROJECT CONFIGURATION
# -----------------------------------

IMAGE_SIZE = (200, 200)
BATCH_SIZE = 16
EPOCHS = 5

TRAIN_DIR = "data/train"
VALIDATION_DIR = "data/validation"

print("TensorFlow version:", tf.__version__)

# -----------------------------------
# 2. CHECK DATASET DIRECTORIES
# -----------------------------------

for folder in [TRAIN_DIR, VALIDATION_DIR]:
    if not os.path.isdir(folder):
        raise FileNotFoundError(
            "Dataset folder not found: " + folder
        )

# Keep class mapping consistent
CLASS_NAMES = ["Fire", "No Fire"]

# -----------------------------------
# 3. LOAD TRAINING DATA
# -----------------------------------

train_dataset = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    labels="inferred",
    label_mode="binary",
    class_names=CLASS_NAMES,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=True,
    seed=42
)

# -----------------------------------
# 4. LOAD VALIDATION DATA
# -----------------------------------

validation_dataset = tf.keras.utils.image_dataset_from_directory(
    VALIDATION_DIR,
    labels="inferred",
    label_mode="binary",
    class_names=CLASS_NAMES,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

print("Class mapping:", train_dataset.class_names)

# -----------------------------------
# 5. DISPLAY DATASET INFORMATION
# -----------------------------------

train_count = sum(
    images.shape[0]
    for images, labels in train_dataset
)

validation_count = sum(
    images.shape[0]
    for images, labels in validation_dataset
)

print("Training images:", train_count)
print("Validation images:", validation_count)

# -----------------------------------
# 6. BUILD CNN MODEL
# -----------------------------------

model = Sequential([

    # Normalize pixel values
    Rescaling(1.0 / 255),

    # Image augmentation
    RandomFlip("horizontal"),
    RandomRotation(0.1),
    RandomZoom(0.1),

    # First convolution block
    Conv2D(32, (3, 3), activation="relu"),
    MaxPooling2D((2, 2)),

    # Second convolution block
    Conv2D(32, (3, 3), activation="relu"),
    MaxPooling2D((2, 2)),

    # Third convolution block
    Conv2D(64, (3, 3), activation="relu"),
    MaxPooling2D((2, 2)),

    # Fourth convolution block
    Conv2D(64, (3, 3), activation="relu"),
    MaxPooling2D((2, 2)),

    # Classification layers
    Flatten(),
    Dense(64, activation="relu"),
    Dropout(0.5),
    Dense(1, activation="sigmoid")

])

# -----------------------------------
# 7. COMPILE MODEL
# -----------------------------------

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

print("\nCNN MODEL SUMMARY")
model.build((None, 200, 200, 3))
model.summary()

# -----------------------------------
# 8. TRAIN MODEL
# -----------------------------------

print("\nStarting CNN training...")

history = model.fit(
    train_dataset,
    validation_data=validation_dataset,
    epochs=EPOCHS
)

# -----------------------------------
# 9. SAVE TRAINED MODEL
# -----------------------------------

model.save("forest_fire_model.keras")

print("\nModel saved successfully!")

# -----------------------------------
# 10. DISPLAY ACCURACY GRAPH
# -----------------------------------

plt.figure(figsize=(8, 5))

plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")

plt.title("Forest Fire Detection - Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid()

plt.savefig("accuracy.png")
plt.show()

# -----------------------------------
# 11. DISPLAY LOSS GRAPH
# -----------------------------------

plt.figure(figsize=(8, 5))

plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")

plt.title("Forest Fire Detection - Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid()

plt.savefig("loss.png")
plt.show()

print("\nPROJECT TRAINING COMPLETED!")

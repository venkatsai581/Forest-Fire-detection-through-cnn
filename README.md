# Forest Fire Detection Through UAV Imagery Using CNN

## Project Overview

Forest fires are a major environmental threat that cause damage to forests, wildlife, property, and human life. Early detection can help reduce their impact.

This project uses **Convolutional Neural Networks (CNN)** and aerial forest images to classify images into two categories:

- **Fire** – Images containing visible forest fire.
- **No Fire** – Images without visible forest fire.

The model is trained using labeled images and can predict whether a new input image belongs to the Fire or No Fire category.

## Objectives

- Detect forest fires using UAV (Unmanned Aerial Vehicle) imagery.
- Develop an image classification model using CNN.
- Preprocess and classify forest images.
- Predict Fire or No Fire for a given input image.
- Display prediction confidence.

## Technologies Used

- Python
- TensorFlow
- Keras
- NumPy
- Matplotlib
- Pillow
- Convolutional Neural Network (CNN)

## Project Structure

```text
Forest-Fire-Detection-through-UAV-imagery-using-CNN/
│
├── data/
│   ├── train/
│   │   ├── Fire/
│   │   └── No Fire/
│   │
│   └── validation/
│       ├── Fire/
│       └── No Fire/
│
├── first.py
├── predict.py
├── forest_fire_model.keras
├── accuracy.png
├── loss.png
├── transfer.ipynb
├── README.md
└── .gitignore
```

## Dataset

The dataset contains two classes:

1. Fire
2. No Fire

Dataset used in this implementation:

- Training images: 1,914
- Validation images: 182

The images are resized to 200 × 200 pixels before being passed to the CNN model.

## CNN Model Architecture

The model consists of:

1. Image rescaling and preprocessing.
2. Random flip, rotation, and zoom augmentation.
3. Convolutional layers for feature extraction.
4. Max pooling layers for dimensionality reduction.
5. Flatten layer.
6. Fully connected Dense layer.
7. Dropout for reducing overfitting.
8. Sigmoid output layer for binary classification.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/venkatsai581/Forest-Fire-detection-through-cnn.git
```

### 2. Open the project folder

```bash
cd Forest-Fire-detection-through-cnn
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install tensorflow numpy matplotlib pillow scikit-learn
```

## Model Training

Run the following command to train the CNN model:

```bash
python first.py
```

After training, the model is saved as:

```text
forest_fire_model.keras
```

Training accuracy and loss graphs are also generated.

## Prediction

To predict a forest image, run:

```bash
python predict.py "data/validation/Fire/fire-9618.6595837.png"
```

For a No Fire image:

```bash
python predict.py "data/validation/No Fire/forrest-9674.6480727.png"
```

The program displays:

- Input image path
- Predicted class
- Prediction confidence

## Training Results

The initial five-epoch training run achieved:

- Training accuracy: 90.07%
- Validation accuracy: 86.81%

These values are from the fifth epoch. The best validation accuracy during this run was 88.46% at epoch four.

Further evaluation using precision, recall, F1-score, and a confusion matrix is recommended.

## Future Enhancements

- Improve model accuracy using additional training data.
- Compare CNN performance with transfer learning models such as VGG19.
- Develop a web-based interface for uploading forest images.
- Integrate real-time UAV image processing.
- Explore fire localization and alert generation.

## Applications

- Forest fire monitoring.
- Environmental protection.
- Forest management.
- Early warning and disaster prevention research.

## Note

This project is an image classification prototype for educational and research purposes. Its predictions should not be used as the sole basis for real-world fire emergency decisions.

## Author

**Ketha Venkata Sai Krishna**

GitHub: https://github.com/venkatsai581

---

If you find this project useful, consider giving the repository a star!

# AI-Based Skin Cancer Detection Using Dermoscopic Images

## Project Overview
This project uses deep learning and the HAM10000 dataset to classify dermoscopic skin images into two categories: Benign and Malignant.

## Technologies Used
- Python
- TensorFlow and Keras
- EfficientNetB0
- OpenCV
- NumPy
- Pandas
- Matplotlib
- Scikit-learn

## Model Architecture
- EfficientNetB0 with ImageNet pretrained weights
- Transfer learning
- Global Average Pooling
- Dropout
- Sigmoid output layer

## Image Preprocessing
- Image resizing to 224 × 224
- Hair removal using OpenCV morphological operations and inpainting
- Image preparation for EfficientNetB0

## Model Evaluation
The model is evaluated using:
- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion matrix

## Project Files
- `check_dataset.py` – Dataset checking
- `prepare_dataset.py` – Dataset preparation
- `train_model.py` – Model training and evaluation
- `predict.py` – Image prediction demonstration

## Dataset
HAM10000 dataset. Dataset files are not included in this repository.

## Disclaimer
This is an educational and academic project. Its predictions are not medical diagnoses and should not be used for clinical decisions.

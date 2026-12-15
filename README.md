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

## Model Results and Visualizations

### 1. Training Accuracy
![Accuracy Graph](accuracy_graph.png)

### 2. Training Loss
![Loss Graph](loss_graph.png)

### 3. Confusion Matrix
![Confusion Matrix](confusion_matrix.png)

### 4. ROC Curve
![ROC Curve](roc_curve.png)

### Model Performance
- Test Accuracy: 76%
- Test AUC: 85.85%
- Malignant Recall: 83%
- Malignant Precision: 42%

*These results are from the current experimental model and are not clinical performance claims.*
## Dataset
HAM10000 dataset. Dataset files are not included in this repository.

## Disclaimer
This is an educational and academic project. Its predictions are not medical diagnoses and should not be used for clinical decisions.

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
<img width="576" height="360" alt="accuracy_graph" src="https://github.com/user-attachments/assets/90e8465f-c64b-453e-80f6-11280e217434" />


### 2. Training Loss
<img width="576" height="360" alt="loss_graph" src="https://github.com/user-attachments/assets/2462924f-7421-4bc0-99b1-e0cb58219e27" />


### 3. Confusion Matrix
<img width="432" height="288" alt="confusion_matrix" src="https://github.com/user-attachments/assets/b7f285a9-b701-4177-955e-9f29d22cc77d" />


### 4. ROC Curve
<img width="504" height="360" alt="roc_curve" src="https://github.com/user-attachments/assets/8702827d-7272-4d98-94dc-5704623fb4e1" />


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

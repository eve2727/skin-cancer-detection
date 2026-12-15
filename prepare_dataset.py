# -*- coding: utf-8 -*-
"""
Created on Tue Dec 15 16:44:24 2026

@author: Evelin
"""

import pandas as pd
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit

# Paths
CSV_PATH = Path(r"D:\Ham10000\ham10000_metadata.csv")
IMAGE_DIR = Path(r"D:\Ham10000\dataset_backup")

# Load metadata
df = pd.read_csv(CSV_PATH)

# Keep only binary classes
df = df[df["diagnosis_1"].isin(["Benign", "Malignant"])].copy()

# Match image filenames
available_ids = {p.stem for p in IMAGE_DIR.rglob("*.jpg")}
df = df[df["isic_id"].astype(str).isin(available_ids)].copy()

# Group by lesion to avoid data leakage
groups = df["lesion_id"].fillna(df["isic_id"]).astype(str)

# Split: 80% training, 10% validation, 10% testing
split1 = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, temp_idx = next(split1.split(df, groups=groups))

train_df = df.iloc[train_idx]
temp_df = df.iloc[temp_idx]

temp_groups = temp_df["lesion_id"].fillna(temp_df["isic_id"]).astype(str)

split2 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=42)
val_idx, test_idx = next(split2.split(temp_df, groups=temp_groups))

val_df = temp_df.iloc[val_idx]
test_df = temp_df.iloc[test_idx]

# Save CSV files
train_df.to_csv("train.csv", index=False)
val_df.to_csv("validation.csv", index=False)
test_df.to_csv("test.csv", index=False)

print("Dataset split completed!")
print("Training:", len(train_df))
print("Validation:", len(val_df))
print("Testing:", len(test_df))

print("\nTraining distribution:")
print(train_df["diagnosis_1"].value_counts())

print("\nValidation distribution:")
print(val_df["diagnosis_1"].value_counts())

print("\nTesting distribution:")
print(test_df["diagnosis_1"].value_counts())

import cv2
import numpy as np

IMAGE_SIZE = (224, 224)

def preprocess_image(image_path):
    image = cv2.imread(str(image_path))

    if image is None:
        return None

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, IMAGE_SIZE)

    # Hair removal
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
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

    # Normalization
    image = image.astype("float32")

    return image
# Test preprocessing on one image
sample_image = next(IMAGE_DIR.rglob("*.jpg"))

processed_image = preprocess_image(sample_image)

if processed_image is not None:
    print("Image preprocessing successful!")
    print("Image shape:", processed_image.shape)
    print("Data type:", processed_image.dtype)
else:
    print("Image could not be loaded.")
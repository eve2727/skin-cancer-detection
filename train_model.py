
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import GlobalAveragePooling2D, Dropout, Dense
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    roc_auc_score
)


# ==========================================
# 1. PATHS AND SETTINGS
# ==========================================

IMAGE_DIR = Path(r"D:\Ham10000\dataset_backup")

TRAIN_CSV = r"D:\Ham10000\train.csv"
VAL_CSV = r"D:\Ham10000\validation.csv"
TEST_CSV = r"D:\Ham10000\test.csv"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 10


# ==========================================
# 2. LOAD CSV FILES
# ==========================================

train_df = pd.read_csv(TRAIN_CSV)
val_df = pd.read_csv(VAL_CSV)
test_df = pd.read_csv(TEST_CSV)

print("Training images:", len(train_df))
print("Validation images:", len(val_df))
print("Testing images:", len(test_df))


# ==========================================
# 3. CREATE IMAGE PATH MAPPING
# ==========================================

image_map = {}

for image_path in IMAGE_DIR.rglob("*.jpg"):
    image_id = image_path.stem

    if image_id in image_map:
        raise ValueError(
            f"Duplicate image ID found: {image_id}"
        )

    image_map[image_id] = str(image_path)

print("Images found:", len(image_map))


# ==========================================
# 4. IMAGE PREPROCESSING
# ==========================================

def preprocess_image(image_path):

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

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

    # Keep pixel values in 0–255 for EfficientNetB0
    return image.astype("float32")


# ==========================================
# 5. CREATE TENSORFLOW DATASET
# ==========================================

def create_dataset(df, training=False):

    ids = df["isic_id"].astype(str)

    missing_ids = [
        image_id for image_id in ids
        if image_id not in image_map
    ]

    if missing_ids:
        raise ValueError(
            f"{len(missing_ids)} images are missing. "
            f"Example: {missing_ids[:5]}"
        )

    paths = [image_map[image_id] for image_id in ids]

    labels = (
        df["diagnosis_1"] == "Malignant"
    ).astype("float32").values

    dataset = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    def load_image(path, label):

        def process_image(path_bytes):
            path = path_bytes.decode("utf-8")
            return preprocess_image(path)

        image = tf.numpy_function(
            process_image,
            [path],
            tf.float32
        )

        image.set_shape((224, 224, 3))

        return image, label

    dataset = dataset.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    if training:
        dataset = dataset.shuffle(1000)

    dataset = dataset.batch(BATCH_SIZE)

    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset


print("\nLoading datasets...")

train_data = create_dataset(train_df, training=True)
val_data = create_dataset(val_df)
test_data = create_dataset(test_df)

print("All datasets loaded successfully!")


# ==========================================
# 6. CLASS WEIGHTS
# ==========================================

y_train = (
    train_df["diagnosis_1"] == "Malignant"
).astype(int)

weights = compute_class_weight(
    class_weight="balanced",
    classes=np.array([0, 1]),
    y=y_train
)

class_weights = {
    0: weights[0],
    1: weights[1]
}

print("\nClass weights:", class_weights)


# ==========================================
# 7. BUILD EFFICIENTNETB0 MODEL
# ==========================================

base_model = EfficientNetB0(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

base_model.trainable = False

x = base_model.output

x = GlobalAveragePooling2D()(x)

x = Dropout(0.3)(x)

output = Dense(
    1,
    activation="sigmoid"
)(x)

model = Model(
    inputs=base_model.input,
    outputs=output
)


# ==========================================
# 8. COMPILE MODEL
# ==========================================

model.compile(
    optimizer=Adam(learning_rate=1e-4),
    loss="binary_crossentropy",
    metrics=[
        "accuracy",
        tf.keras.metrics.AUC(name="auc")
    ]
)

model.summary()


# ==========================================
# 9. TRAINING CALLBACKS
# ==========================================

callbacks = [

    tf.keras.callbacks.EarlyStopping(
        patience=3,
        restore_best_weights=True
    ),

    tf.keras.callbacks.ModelCheckpoint(
        "best_skin_model.keras",
        save_best_only=True,
        monitor="val_loss"
    )
]


# ==========================================
# 10. TRAIN MODEL
# ==========================================

print("\nStarting model training...")

history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks
)


# ==========================================
# 11. SAVE MODEL
# ==========================================

model.save("skin_cancer_model.keras")

print("\nModel saved successfully!")


# ==========================================
# 12. TEST DATASET EVALUATION
# ==========================================

print("\nEvaluating test dataset...")

test_results = model.evaluate(test_data)

print("\nTest Loss:", test_results[0])
print("Test Accuracy:", test_results[1])
print("Test AUC:", test_results[2])


# ==========================================
# 13. PREDICTIONS
# ==========================================

y_true = (
    test_df["diagnosis_1"] == "Malignant"
).astype(int).values

y_probability = model.predict(test_data).ravel()

y_pred = (y_probability >= 0.5).astype(int)


# ==========================================
# 14. CLASSIFICATION REPORT
# ==========================================

print("\nClassification Report:")

print(
    classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Benign", "Malignant"],
        zero_division=0
    )
)


# ==========================================
# 15. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1]
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Benign", "Malignant"]
)

display.plot(cmap="Blues")

plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()


# ==========================================
# 16. ROC CURVE
# ==========================================

fpr, tpr, thresholds = roc_curve(
    y_true,
    y_probability
)

roc_auc = roc_auc_score(
    y_true,
    y_probability
)

plt.figure(figsize=(7, 5))

plt.plot(
    fpr,
    tpr,
    label=f"ROC AUC = {roc_auc:.3f}"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.tight_layout()
plt.savefig("roc_curve.png")
plt.show()


# ==========================================
# 17. TRAINING GRAPHS
# ==========================================

plt.figure(figsize=(8, 5))

plt.plot(history.history["accuracy"], label="Training")
plt.plot(history.history["val_accuracy"], label="Validation")

plt.title("Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.tight_layout()
plt.savefig("accuracy_graph.png")
plt.show()


plt.figure(figsize=(8, 5))

plt.plot(history.history["loss"], label="Training")
plt.plot(history.history["val_loss"], label="Validation")

plt.title("Model Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.tight_layout()
plt.savefig("loss_graph.png")
plt.show()


from sklearn.metrics import precision_score, recall_score, f1_score

# Get validation predictions
val_probability = model.predict(val_data).ravel()

val_true = (
    val_df["diagnosis_1"] == "Malignant"
).astype(int).values

print("\nThreshold comparison:")

for threshold in [0.3, 0.4, 0.5, 0.6, 0.7]:

    val_pred = (val_probability >= threshold).astype(int)

    precision = precision_score(val_true, val_pred, zero_division=0)
    recall = recall_score(val_true, val_pred, zero_division=0)
    f1 = f1_score(val_true, val_pred, zero_division=0)

    print(
        f"Threshold: {threshold} | "
        f"Precision: {precision:.3f} | "
        f"Recall: {recall:.3f} | "
        f"F1: {f1:.3f}"
    )

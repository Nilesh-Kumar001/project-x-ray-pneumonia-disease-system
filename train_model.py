import os
import numpy as np
import tensorflow as tf

from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau
)
from sklearn.utils.class_weight import compute_class_weight

# ============================================================
# MEDVISION AI - PNEUMONIA MODEL TRAINING (FINE-TUNED)
# ============================================================

print("=" * 60)
print("MEDVISION AI - PNEUMONIA MODEL TRAINING")
print("=" * 60)

# ============================================================
# DATASET PATHS
# ============================================================
TRAIN_DIR = r"D:\d driver folder\chest_xray\train"
VAL_DIR = r"D:\d driver folder\chest_xray\val"
TEST_DIR = r"D:\d driver folder\chest_xray\test"

# ============================================================
# SETTINGS
# ============================================================
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 15  # Fine-tuning mein jaldi accuracy aayegi
MODEL_FILE = "medvision_pneumonia.keras"

# ============================================================
# LOAD DATASETS
# ============================================================
print("\nLoading datasets...")

train_data = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR, image_size=IMG_SIZE, batch_size=BATCH_SIZE, label_mode="binary", shuffle=True, seed=42
)
val_data = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR, image_size=IMG_SIZE, batch_size=BATCH_SIZE, label_mode="binary", shuffle=False
)
test_data = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR, image_size=IMG_SIZE, batch_size=BATCH_SIZE, label_mode="binary", shuffle=False
)

class_names = train_data.class_names
print("Classes:", class_names)
# IMPORTANT: confirm this prints ['NORMAL', 'PNEUMONIA'] (alphabetical order).
# Index 0 = NORMAL, Index 1 = PNEUMONIA -- this must match the threshold
# logic in app.py's predict_pneumonia_with_cnn().

AUTOTUNE = tf.data.AUTOTUNE
train_data = train_data.prefetch(AUTOTUNE)
val_data = val_data.prefetch(AUTOTUNE)
test_data = test_data.prefetch(AUTOTUNE)

# ============================================================
# COUNT IMAGES & CLASS WEIGHTS
# ============================================================
valid_extensions = (".jpg", ".jpeg", ".png", ".bmp")
class_counts = {}

for class_index, class_name in enumerate(class_names):
    folder = os.path.join(TRAIN_DIR, class_name)
    count = sum(1 for f in os.listdir(folder) if f.lower().endswith(valid_extensions))
    class_counts[class_index] = count

print("Class counts:", class_counts)

all_labels = []
for class_index, count in class_counts.items():
    all_labels.extend([class_index] * count)

classes = np.unique(all_labels)
weights = compute_class_weight(class_weight="balanced", classes=classes, y=np.array(all_labels))
class_weights = {int(classes[i]): float(weights[i]) for i in range(len(classes))}

print("Class weights applied:", class_weights)

# ============================================================
# DATA AUGMENTATION
# ============================================================
data_augmentation = tf.keras.Sequential([
    layers.RandomRotation(0.05),
    layers.RandomZoom(0.10)
    # RandomContrast hata diya hai kyunki pre-processing ke pehle ye issue kar sakta hai
], name="xray_augmentation")

# ============================================================
# LOAD MOBILENETV2 (WITH FINE-TUNING)
# ============================================================
print("\nLoading MobileNetV2...")
base_model = MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

# 1. Base model ko unfreeze karo
base_model.trainable = True

# 2. Shuruati layers ko freeze rakho, sirf aakhri ki layers ko train hone do (Medical features ke liye)
fine_tune_at = 100
for layer in base_model.layers[:fine_tune_at]:
    layer.trainable = False

print(f"Fine-tuning enabled from layer {fine_tune_at} onwards!")

# ============================================================
# BUILD MODEL
# ============================================================
inputs = tf.keras.Input(shape=(224, 224, 3), name="xray_input")

x = data_augmentation(inputs)
x = tf.keras.applications.mobilenet_v2.preprocess_input(x)

# ------------------------------------------------------------
# CRITICAL FIX: training=False (was training=True)
# ------------------------------------------------------------
# This was the root cause of wrong/unstable predictions.
#
# Even during fine-tuning, BatchNorm layers inside the base model
# must stay in INFERENCE mode (use their learned moving mean/variance),
# not TRAINING mode (use current-batch statistics). This is the
# official TensorFlow transfer-learning recommendation.
#
# Why this broke predictions in app.py:
#   - training=True gets baked into the saved model graph as a
#     literal Python bool -- it does NOT automatically switch to
#     inference mode when you later call model.predict().
#   - With batch_size=1 (single uploaded X-ray), BatchNorm computed
#     "batch statistics" from ONE sample -> near-zero variance ->
#     unstable/garbage normalized features -> wrong predictions on
#     every image, regardless of content.
#
# training=False fixes this for BOTH training stability and
# correct behavior at inference time.
x = base_model(x, training=False)

x = layers.GlobalAveragePooling2D()(x)
x = layers.BatchNormalization()(x)
x = layers.Dropout(0.50)(x)  # Dropout thoda badha diya to prevent overfitting
x = layers.Dense(128, activation="relu")(x)
x = layers.Dropout(0.30)(x)
outputs = layers.Dense(1, activation="sigmoid", name="pneumonia_probability")(x)

model = models.Model(inputs=inputs, outputs=outputs, name="MedVision_Pneumonia_Model")

# ============================================================
# COMPILE MODEL
# ============================================================
# Learning rate BOHOT chhota rakhna zaroori hai kyunki hum fine-tune kar rahe hain
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss="binary_crossentropy",
    metrics=[
        tf.keras.metrics.BinaryAccuracy(name="accuracy"),
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall"),
        tf.keras.metrics.AUC(name="auc")
    ]
)

# ============================================================
# CALLBACKS & TRAINING
# ============================================================
callbacks = [
    EarlyStopping(monitor="val_auc", mode="max", patience=5, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7, verbose=1),
    ModelCheckpoint(filepath=MODEL_FILE, monitor="val_auc", mode="max", save_best_only=True, verbose=1)
]

print("\nSTARTING TRAINING...")
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks,
    verbose=1
)

# ============================================================
# EVALUATE & SAVE
# ============================================================
print("\nFINAL TEST RESULTS...")
test_results = model.evaluate(test_data, verbose=1)
for metric_name, value in zip(model.metrics_names, test_results):
    print(f"{metric_name}: {value:.4f}")

model.save(MODEL_FILE)
print(f"\nTRAINING COMPLETED. Model saved as: {MODEL_FILE}")
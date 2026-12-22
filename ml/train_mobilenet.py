import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_recall_fscore_support
from sklearn.utils.class_weight import compute_class_weight

tf.random.set_seed(42)
np.random.seed(42)

DATA_DIR = Path("datasets/processed")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

IMG_SIZE = (224, 224)
BATCH_SIZE = 16

# 1. Load Datasets
train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR / "train",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    seed=42,
)
val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR / "val",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=False,
)
test_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR / "test",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=False,
)

class_names = train_ds.class_names

# Compute balanced class weights to fix Grade3 under-prediction
y_train_int = np.concatenate([y.numpy() for _, y in train_ds], axis=0).argmax(axis=1)
weights = compute_class_weight(class_weight="balanced", classes=np.unique(y_train_int), y=y_train_int)
class_weight_dict = {i: float(w) for i, w in enumerate(weights)}
print("Class Weights:", class_weight_dict)

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().prefetch(AUTOTUNE)
val_ds = val_ds.cache().prefetch(AUTOTUNE)
test_ds = test_ds.cache().prefetch(AUTOTUNE)

# 2. Data Augmentation Pipeline (Day 11)
data_augmentation = models.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.2),
    layers.RandomZoom(0.15),
    layers.RandomContrast(0.1),
], name="augmentation")

# 3. Build MobileNetV2 Transfer Learning Model (Day 12)
base_model = MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet",
)
base_model.trainable = False  # Phase 1: Freeze pre-trained backbone

inputs = layers.Input(shape=(224, 224, 3))
x = data_augmentation(inputs)
x = layers.Lambda(preprocess_input)(x)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
x = layers.Dense(128, activation="relu")(x)
x = layers.Dropout(0.2)(x)
outputs = layers.Dense(len(class_names), activation="softmax")(x)

model = models.Model(inputs, outputs)
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

print("\n--- Phase 1: Training Classifier Head (Frozen MobileNetV2) ---")
early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss", patience=6, restore_best_weights=True
)
model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=25,
    class_weight=class_weight_dict,
    callbacks=[early_stop],
    verbose=1,
)

# Phase 2: Unfreeze top 30 layers for gentle fine-tuning
base_model.trainable = True
for layer in base_model.layers[:-30]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

print("\n--- Phase 2: Fine-Tuning Top Layers ---")
early_stop_ft = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss", patience=6, restore_best_weights=True
)
model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=20,
    class_weight=class_weight_dict,
    callbacks=[early_stop_ft],
    verbose=1,
)

# Save MobileNetV2 model
mobilenet_path = MODEL_DIR / "mobilenetv2_groundnut.keras"
model.save(mobilenet_path)

# 4. Day 13 & 14: Evaluate & Compare Baseline CNN vs MobileNetV2
y_true = np.concatenate([y.numpy() for _, y in test_ds], axis=0).argmax(axis=1)
y_pred_mob = model.predict(test_ds, verbose=0).argmax(axis=1)

print("\n==============================================")
print(" DAY 13-14: MOBILENETV2 TEST EVALUATION")
print("==============================================")
mob_acc = accuracy_score(y_true, y_pred_mob)
mob_p, mob_r, mob_f1, _ = precision_recall_fscore_support(y_true, y_pred_mob, average="macro", zero_division=0)
print(f"MobileNetV2 Test Accuracy : {mob_acc*100:.2f}%")
print(f"Macro Precision           : {mob_p:.4f}")
print(f"Macro Recall              : {mob_r:.4f}")
print(f"Macro F1-Score            : {mob_f1:.4f}\n")
print(classification_report(y_true, y_pred_mob, target_names=class_names, zero_division=0))

cm_mob = confusion_matrix(y_true, y_pred_mob)
print("MobileNetV2 Confusion Matrix:\n", cm_mob)

# Load Baseline CNN for side-by-side comparison if present
baseline_path = MODEL_DIR / "baseline_cnn.keras"
if baseline_path.exists():
    base_cnn = tf.keras.models.load_model(baseline_path)
    y_pred_base = base_cnn.predict(test_ds, verbose=0).argmax(axis=1)
    base_acc = accuracy_score(y_true, y_pred_base)
    base_p, base_r, base_f1, _ = precision_recall_fscore_support(y_true, y_pred_base, average="macro", zero_division=0)
    cm_base = confusion_matrix(y_true, y_pred_base)

    print("\n--- MODEL COMPARISON SUMMARY (TEST SET) ---")
    print(f"Baseline CNN  -> Acc: {base_acc*100:.2f}% | Prec: {base_p:.3f} | Rec: {base_r:.3f} | F1: {base_f1:.3f}")
    print(f"MobileNetV2   -> Acc: {mob_acc*100:.2f}% | Prec: {mob_p:.3f} | Rec: {mob_r:.3f} | F1: {mob_f1:.3f}")

    # Plot side-by-side Confusion Matrices
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    sns.heatmap(cm_base, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names, ax=axes[0])
    axes[0].set_title(f"Baseline CNN (Acc: {base_acc*100:.1f}%)")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")

    sns.heatmap(cm_mob, annot=True, fmt="d", cmap="Greens", xticklabels=class_names, yticklabels=class_names, ax=axes[1])
    axes[1].set_title(f"MobileNetV2 + Aug (Acc: {mob_acc*100:.1f}%)")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")

    plt.tight_layout()
    plt.savefig(MODEL_DIR / "confusion_matrix_comparison.png", dpi=150)
    print("\nSaved side-by-side confusion matrix to models/confusion_matrix_comparison.png")
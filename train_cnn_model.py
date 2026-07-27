"""
Trains the binary "is this Yugandhar" face classifier.

Changes vs. the original version (per professor's feedback):
  1. Preprocessing filters -> CLAHE lighting normalization applied to every
     training image, matching what live_detection.py does at inference time
  2. Increase dataset -> heavier on-the-fly augmentation on top of whatever
     you generate with augment_dataset.py
  4. Supervised learning, but now trained on properly detected faces
     (see preprocessing.detect_face) instead of crude "top 35% of person
     box" crops, and with a two-phase fine-tune (frozen -> partial unfreeze)
     since a larger dataset can now support it without overfitting as badly

NOTE ON FOLDER STRUCTURE:
  dataset/train_augmented/Yugandhar/...
  dataset/train_augmented/Unknown/...
  dataset/validation/Yugandhar/...
  dataset/validation/Unknown/...

  Run augment_dataset.py first to populate train_augmented/. Validation
  stays un-augmented on purpose, so accuracy numbers are honest.
"""

import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.optimizers import Adam

from preprocessing import IMG_SIZE, clahe_preprocess

BATCH_SIZE = 8            # was 2 - too small a batch gives noisy, unstable gradients
EPOCHS_PHASE1 = 20        # frozen base
EPOCHS_PHASE2 = 15        # fine-tune last layers (skip this phase if your dataset is still small)
TRAIN_PATH = os.path.join("dataset", "train_augmented")
VAL_PATH = os.path.join("dataset", "validation")   # left un-augmented, on purpose
MODEL_SAVE_PATH = "models/mobilenet_face_classifier.keras"

os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)


train_gen = ImageDataGenerator(
    preprocessing_function=clahe_preprocess,
    rotation_range=15,
    zoom_range=0.15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    brightness_range=(0.8, 1.2),
    horizontal_flip=True
).flow_from_directory(
    TRAIN_PATH,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    shuffle=True
)

val_gen = ImageDataGenerator(
    preprocessing_function=clahe_preprocess
).flow_from_directory(
    VAL_PATH,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary'
)

print("Class indices:", train_gen.class_indices)
# Confirm this matches the label handling in live_detection.py
# (expect something like {'Unknown': 0, 'Yugandhar': 1})

# ---- Phase 1: train the classifier head on top of a frozen MobileNetV2 ----
base_model = MobileNetV2(include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3), weights='imagenet')
base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dropout(0.5)(x)
outputs = Dense(1, activation='sigmoid')(x)
model = Model(inputs=base_model.input, outputs=outputs)

model.compile(optimizer=Adam(learning_rate=1e-3), loss='binary_crossentropy', metrics=['accuracy'])

callbacks = [
    EarlyStopping(patience=6, monitor='val_loss', restore_best_weights=True),
    ModelCheckpoint(MODEL_SAVE_PATH, save_best_only=True)
]

print("\n=== Phase 1: training classifier head (base frozen) ===")
model.fit(train_gen, validation_data=val_gen, epochs=EPOCHS_PHASE1, callbacks=callbacks, verbose=1)

# ---- Phase 2: unfreeze the last block of MobileNetV2 and fine-tune gently ----
# Only worth doing once your dataset is reasonably sized (100+ images per
# class). BatchNorm layers stay frozen even while the surrounding conv
# layers unfreeze - unfreezing BatchNorm with a small batch size destabilizes
# training (their running stats get corrupted), which is what caused the
# accuracy collapse seen in the first fine-tune run.
base_model.trainable = True
for layer in base_model.layers[:-20]:
    layer.trainable = False
for layer in base_model.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False

model.compile(optimizer=Adam(learning_rate=1e-5), loss='binary_crossentropy', metrics=['accuracy'])

print("\n=== Phase 2: fine-tuning last layers ===")
model.fit(train_gen, validation_data=val_gen, epochs=EPOCHS_PHASE2, callbacks=callbacks, verbose=1)

print(f"Best model already saved during training at {MODEL_SAVE_PATH}")
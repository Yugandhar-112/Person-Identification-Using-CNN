"""
Loads the SAVED model (the actual .keras file on disk, not an in-memory
model from a training run) and reports which validation images it gets
wrong, and with what confidence.

Run this any time after training to sanity-check the saved model:
    python check_misclassified.py
"""

import os
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from preprocessing import IMG_SIZE, clahe_preprocess

MODEL_PATH = "models/mobilenet_face_classifier.keras"
VAL_PATH = os.path.join("dataset", "validation")
BATCH_SIZE = 8

model = load_model(MODEL_PATH)

val_gen = ImageDataGenerator(
    preprocessing_function=clahe_preprocess
).flow_from_directory(
    VAL_PATH,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    shuffle=False  # IMPORTANT: must not shuffle, or filenames won't line up with predictions
)

print("Class indices:", val_gen.class_indices)

val_gen.reset()
preds = model.predict(val_gen, verbose=0)
filenames = val_gen.filenames
true_labels = val_gen.classes

misclassified_count = 0
for fname, true, pred in zip(filenames, true_labels, preds):
    predicted_label = int(pred[0] >= 0.5)
    if predicted_label != true:
        misclassified_count += 1
        print(f"MISCLASSIFIED: {fname}  (true={true}, predicted_score={pred[0]:.3f})")

print(f"\n{misclassified_count} / {len(filenames)} validation images misclassified.")
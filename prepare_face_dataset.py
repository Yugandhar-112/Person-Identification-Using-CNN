"""
One-time dataset conversion: runs the SAME detect_face() used in
live_detection.py over your existing raw (whole-photo) dataset, and
writes out face-only crops to a new folder structure.

WHY THIS EXISTS:
train_cnn_model.py currently trains on whole photos (dataset/train_augmented/,
straight from augment_dataset.py, resized to 224x224 with no face cropping).
live_detection.py classifies tight Haar-Cascade face crops. Those are two
different kinds of images, so the model was never trained on what it's
actually being asked to classify at inference time - that's the root cause
of live detection scoring ~0 on real photos of you.

This script fixes the mismatch at the data level: point it at your existing
raw train/validation folders (the ORIGINAL un-augmented images, before
augment_dataset.py runs), and it produces a parallel folder of face-only
crops. Run augment_dataset.py on the *output* of this script (not on the
raw whole photos) from now on, so everything downstream - augmentation,
training, validation - operates on faces, matching live inference.

USAGE:
    python prepare_face_dataset.py

Adjust RAW_TRAIN / RAW_VAL / OUT_TRAIN / OUT_VAL below if your raw
(pre-augmentation) folders live somewhere else.
"""

import os
import cv2
from preprocessing import detect_face

RAW_TRAIN = os.path.join("dataset", "train")            # your original ~23/~39 image folders
RAW_VAL = os.path.join("dataset", "validation")          # your existing validation set
OUT_TRAIN = os.path.join("dataset", "train_faces")        # -> feed this into augment_dataset.py
OUT_VAL = os.path.join("dataset", "validation_faces")     # -> point train_cnn_model.py VAL_PATH here

VALID_EXTS = (".jpg", ".jpeg", ".png")


def process_folder(src_root, dst_root):
    os.makedirs(dst_root, exist_ok=True)
    total, cropped, skipped = 0, 0, 0

    for class_name in os.listdir(src_root):
        src_class_dir = os.path.join(src_root, class_name)
        if not os.path.isdir(src_class_dir):
            continue

        dst_class_dir = os.path.join(dst_root, class_name)
        os.makedirs(dst_class_dir, exist_ok=True)

        for fname in os.listdir(src_class_dir):
            if not fname.lower().endswith(VALID_EXTS):
                continue
            total += 1

            src_path = os.path.join(src_class_dir, fname)
            img = cv2.imread(src_path)
            if img is None:
                print(f"  [skip] couldn't read {src_path}")
                skipped += 1
                continue

            # NOTE: detect_face() was written to run on a YOLO *person crop*,
            # but a whole photo works fine as input too - it just searches
            # the full image for the largest face instead of a pre-cropped
            # region.
            face_box = detect_face(img)
            if face_box is None:
                print(f"  [skip] no face detected in {fname}")
                skipped += 1
                continue

            fx1, fy1, fx2, fy2 = face_box
            face_crop = img[fy1:fy2, fx1:fx2]
            if face_crop.size == 0:
                print(f"  [skip] empty crop for {fname}")
                skipped += 1
                continue

            dst_path = os.path.join(dst_class_dir, fname)
            cv2.imwrite(dst_path, face_crop)
            cropped += 1

    print(f"{src_root} -> {dst_root}: {cropped}/{total} cropped, {skipped} skipped")


if __name__ == "__main__":
    print("Processing training set...")
    process_folder(RAW_TRAIN, OUT_TRAIN)

    print("\nProcessing validation set...")
    process_folder(RAW_VAL, OUT_VAL)

    print("\nDone. Next steps:")
    print(f"  1. Run augment_dataset.py with --input {OUT_TRAIN}/Yugandhar --output dataset/train_augmented/Yugandhar")
    print(f"     (repeat for the Unknown class)")
    print(f"  2. In train_cnn_model.py, set VAL_PATH = os.path.join('dataset', 'validation_faces')")
    print(f"  3. Retrain with train_cnn_model.py")
"""
Synthetically expands a small dataset via augmentation.

Addresses professor's feedback point 2: "Increase datasets".

Important: augmentation multiplies what you already have, it doesn't add
variety you don't have. Real new photos are still the highest-value thing
you can add. After running this, aim for at minimum:
  - 150-200+ images of yourself: different rooms, lighting, times of day,
    angles, with/without glasses, closer/farther from camera
  - 150-200+ "not you" images that are AT LEAST as varied as your own set:
    different people, genders, hairstyles, and — importantly, since this
    is what was causing false positives — other people with mustaches or
    beards, and plenty of women, so the model actually learns what
    distinguishes YOU rather than "has facial hair" or "similar skin tone"

Usage:
    python augment_dataset.py --input dataset/train/Yugandhar --output dataset/train_augmented/Yugandhar --count 6
    python augment_dataset.py --input dataset/train/Unknown --output dataset/train_augmented/Unknown --count 6
"""

import argparse
import os
import cv2
import numpy as np


def augment_image(img):
    h, w = img.shape[:2]
    out = img.copy()

    # Random rotation (-15 to 15 degrees)
    angle = np.random.uniform(-15, 15)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    out = cv2.warpAffine(out, M, (w, h), borderMode=cv2.BORDER_REFLECT)

    # Random brightness/contrast jitter
    alpha = np.random.uniform(0.8, 1.2)   # contrast
    beta = np.random.uniform(-25, 25)     # brightness
    out = cv2.convertScaleAbs(out, alpha=alpha, beta=beta)

    # Random horizontal flip
    if np.random.rand() > 0.5:
        out = cv2.flip(out, 1)

    # Random slight zoom/crop
    zoom = np.random.uniform(0.9, 1.0)
    ch, cw = int(h * zoom), int(w * zoom)
    y0 = np.random.randint(0, h - ch + 1)
    x0 = np.random.randint(0, w - cw + 1)
    out = out[y0:y0 + ch, x0:x0 + cw]
    out = cv2.resize(out, (w, h))

    # Mild gaussian noise (simulates webcam sensor noise)
    noise = np.random.normal(0, 4, out.shape).astype(np.int16)
    out = np.clip(out.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Folder of source images")
    parser.add_argument("--output", required=True, help="Folder to write augmented images to")
    parser.add_argument("--count", type=int, default=6, help="Augmented copies per source image")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    images = [f for f in os.listdir(args.input) if f.lower().endswith((".jpg", ".jpeg", ".png"))]

    if not images:
        print(f"No images found in {args.input}")
        return

    total = 0
    for fname in images:
        path = os.path.join(args.input, fname)
        img = cv2.imread(path)
        if img is None:
            continue

        base, ext = os.path.splitext(fname)
        cv2.imwrite(os.path.join(args.output, f"{base}_orig{ext}"), img)
        total += 1

        for i in range(args.count):
            aug = augment_image(img)
            cv2.imwrite(os.path.join(args.output, f"{base}_aug{i}{ext}"), aug)
            total += 1

    print(f"Done. {len(images)} source images -> {total} images written to {args.output}")


if __name__ == "__main__":
    main()
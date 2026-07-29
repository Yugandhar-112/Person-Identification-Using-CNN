import cv2
from tensorflow.keras.models import load_model
from preprocessing import preprocess_face
import numpy as np

img_path = "dataset/validation/Yugandhar/WhatsApp Image 2026-06-18 at 12.09.54.jpeg"

face_bgr = cv2.imread(img_path)
array = preprocess_face(face_bgr)
array = np.expand_dims(array, axis=0)

model = load_model("models/mobilenet_face_classifier.keras")
score = model.predict(array, verbose=0)[0][0]
print(f"Score: {score:.3f}")
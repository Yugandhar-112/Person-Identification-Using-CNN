import cv2
import torch
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

# Load YOLOv5 model (detects persons, class 0)
yolo_model = torch.hub.load('ultralytics/yolov5', 'yolov5s', pretrained=True, trust_repo=True)
yolo_model.conf = 0.5  # Confidence threshold for detections
yolo_model.iou = 0.45  # IOU threshold for non-max suppression

# Load CNN face classification model
cnn_model = load_model('models/mobilenet_face_classifier.keras')
class_labels = ['Yugandhar'] 
print("Models loaded. Target Tracking Active For:", class_labels)

# Open webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Failed to grab frame.")
        break

    # Convert frame to RGB (YOLO expects RGB matrices)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Perform object detection with YOLO
    results = yolo_model(rgb_frame)
    detections = results.xyxy[0].cpu().numpy()  # Get bounding box coordinates

    for det in detections:
        x1, y1, x2, y2, conf, cls = det

        if int(cls) == 0 and conf > 0.5:  # Class 0 = Person profile detection
            x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
            
            # FIX: Dynamically isolate top 35% of bounding box to strip torso/clothing background noise
            box_height = y2 - y1
            face_bottom = int(y1 + (box_height * 0.35))
            face = frame[y1:face_bottom, x1:x2]  # Extract tight head crop

            if face.size == 0:
                continue

            try:
                # Resize cropped head profile to match MobileNetV2 input dimensions (224x224)
                face_resized = cv2.resize(face, (224, 224))

                # Normalize pixels and expand matrix axes to match batch expectations (1, 224, 224, 3)
                face_array = img_to_array(face_resized)
                face_array = np.expand_dims(face_array, axis=0) / 255.0

                # Generate target identification inference
                prediction = cnn_model.predict(face_array, verbose=0)
                score = float(prediction[0][0])  # Extract binary sigmoid scalar output value

                # Single-Class Threshold Decision Engine
                if score >= 0.70:
                    label_text = f"{class_labels[0]} ({score * 100:.1f}%)"
                    box_color = (0, 255, 0)  # Green box for positive recognition matches
                else:
                    label_text = f"Unknown Person ({(1.0 - score) * 100:.1f}%)"
                    box_color = (0, 0, 255)  # Red box for unrecognized profiles

                # Render geometric markers and metadata text overlays onto window frames
                cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
                cv2.putText(frame, label_text, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, box_color, 2)

            except Exception as e:
                print("Error during runtime classification pipeline:", e)

    # Display execution stream window
    cv2.imshow('YOLOv5 + MobileNetV2 Binary Tracker', frame)

    # Terminate framework on processing 'q' key strike
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release frame allocations and clear memory space references
cap.release()
cv2.destroyAllWindows()
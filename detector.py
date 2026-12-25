
from ultralytics import YOLO
import cv2
import numpy as np

# Load pretrained YOLO11 model
model = YOLO("yolo11s.pt")


def detect_road_objects(image):

    image_array = np.array(image)

    results = model.predict(
        source=image_array,
        conf=0.15,
        imgsz=640
    )

    result = results[0]

    # Draw bounding boxes and labels
    annotated_image = result.plot()

    annotated_image = cv2.cvtColor(
        annotated_image,
        cv2.COLOR_BGR2RGB
    )

    detections = []

    for box in result.boxes:

        class_id = int(box.cls[0])
        class_name = model.names[class_id]
        confidence = float(box.conf[0])

        detections.append({
            "object": class_name,
            "confidence": round(confidence * 100, 2)
        })

    return annotated_image, detections

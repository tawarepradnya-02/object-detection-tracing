
from ultralytics import YOLO
import cv2
import numpy as np

# Load trained road damage model
model = YOLO("yolo12s_RDD2022_best.pt")

# Road damage class mapping
DAMAGE_LABELS = {
    "D00": "Longitudinal Crack",
    "D10": "Transverse Crack",
    "D20": "Alligator Crack",
    "D40": "Pothole",
    "Repair": "Repaired Road"
}


def detect_road_damage(image):

    if model is None:
        return None, [], "Road damage model is not configured."

    image_array = np.array(image)

    results = model.predict(
        source=image_array,
        conf=0.35,
        imgsz=640
    )

    result = results[0]

    annotated_image = result.plot()

    annotated_image = cv2.cvtColor(
        annotated_image,
        cv2.COLOR_BGR2RGB
    )

    damages = []

    for box in result.boxes:

        class_id = int(box.cls[0])
        class_name = model.names[class_id]
        confidence = float(box.conf[0])

        damage_name = DAMAGE_LABELS.get(
            class_name, class_name
        )

        damages.append({
            "damage": damage_name,
            "confidence": round(confidence * 100, 2)
        })

    return annotated_image, damages, None

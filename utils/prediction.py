import json
import numpy as np
from .preprocessing import vgg_input

def load_model(name, directory):
    if name == "VGG-16":
        from tensorflow.keras.models import load_model as keras_load
        classes = json.loads((directory / "vgg16_class_names.json").read_text())
        model = keras_load(directory / "vgg16_waste_model.keras", compile=False)
        if not isinstance(classes, list) or model.output_shape[-1] != len(classes):
            raise ValueError("The saved class mapping does not match the VGG-16 model.")
        return model, classes
    from ultralytics import YOLO
    model = YOLO(str(directory / "yolov8_best.pt"))
    if model.task != "classify":
        raise ValueError("Use a trained YOLO classification model.")
    return model, model.names

def predict(image, name, model, classes):
    if name == "VGG-16":
        scores = model.predict(vgg_input(image), verbose=0)[0]
    else:
        result = model.predict(source=image, imgsz=224, device="cpu", verbose=False)[0]
        scores = result.probs.data.cpu().numpy()
    if not np.isfinite(scores).all():
        raise ValueError("The model returned invalid scores.")
    index = int(np.argmax(scores))
    return str(classes[index]), float(scores[index]), [
        {"Category": str(classes[i]), "Score": float(scores[i])}
        for i in np.argsort(scores)[::-1][:3]
    ]

def recommendation(category):
    name = category.lower()
    if any(word in name for word in ("plastic", "metal", "glass", "paper", "cardboard")):
        return "Separate this material for recycling if accepted by your local collection service."
    if any(word in name for word in ("food", "vegetation")):
        return "Use an organic waste collection or composting option where locally accepted."
    return "Keep this material separate and follow your local waste collection guidance."

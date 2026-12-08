import numpy as np
from PIL import Image, ImageOps

def read_image(upload):
    image = Image.open(upload)
    if image.format not in ("JPEG", "PNG"):
        raise ValueError("Please upload a JPG, JPEG or PNG image.")
    image.load()
    return ImageOps.exif_transpose(image).convert("RGB")

def vgg_input(image):
    from tensorflow.keras.applications.vgg16 import preprocess_input
    image = image.resize((224, 224), Image.Resampling.BILINEAR)
    batch = np.expand_dims(np.asarray(image, dtype=np.float32), 0)
    return preprocess_input(batch)

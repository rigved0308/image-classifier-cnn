import json
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

IMG_SIZE = (128, 128)

model = load_model("cnn_model.h5")

with open("class_names.json", "r") as f:
    CLASS_NAMES = json.load(f)


def predict_image(img_path):
    img = image.load_img(img_path, target_size=IMG_SIZE)
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    preds = model.predict(img_array, verbose=0)[0]
    pred_index = int(np.argmax(preds))

    return {
        "label": CLASS_NAMES[pred_index],
        "confidence": float(preds[pred_index]),
        "all_scores": {
            CLASS_NAMES[i]: float(preds[i]) for i in range(len(CLASS_NAMES))
        },
    }
import numpy as np
import tensorflow as tf 

from PIL import Image
from src.config import MODEL_PATH, CLASS_NAMES, THRESHOLD, DATA


from src.data_preprocessing import preprocess_data, preprocess_image


def load_model():
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    return model


def predict_image(model, image):
    processed_image = preprocess_image(image=image)
    X = np.expand_dims(processed_image, axis=0)

    probability = float(model.predict(X, verbose=0)[0][0])


    label = int(probability >= THRESHOLD)
    predicted_class = CLASS_NAMES[label]

    return {
        "predicted_class": predicted_class,
        "predicted_label": label,
        "normal_score": round(1-probability, 4),
        "pneumonia_score": round(probability, 4),
        "threshold": THRESHOLD,
        
    }


if __name__ == "__main__":
    model = load_model()
    predicted_dir = DATA / "test/PNEUMONIA"
    for img_path in sorted(predicted_dir.iterdir()):
        if img_path.suffix.lower() not in [".png", ".jpg", ".jpeg"]:
            continue
        with Image.open(img_path) as image:
            result = predict_image(model=model, image=image)

        print(f"\n Image name is {img_path.name}")

        for key, value in result.items():
            print(f"{key:20s}: {value}")    





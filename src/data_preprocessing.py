import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image, ImageOps

from src.config import IMAGE_SIZE, BATCH_SIZE, CLASS_NAMES

from src.data_ingestion import ingest_data

import ipdb

def preprocess_image(image):
    image = ImageOps.exif_transpose(image=image)

    image = image.convert("L")

    image = image.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    image = np.asarray(image, dtype=np.float32)

    image = np.expand_dims(image, axis=-1)

    return image



def preprocess_data(df: pd.DataFrame):
    images = []
    labels = []
    # ipdb.set_trace()

    if df.empty:
        raise ValueError("Input dataframe is empty")

    for _, record in df.iterrows():
        with Image.open(record["image_path"]) as image:
            processed_image = preprocess_image(image=image)
        images.append(processed_image)
        labels.append(record["label"])


    X = np.stack(images)
    
    y = np.asarray(labels, dtype=np.int32)

    return X, y


if __name__ == "__main__":
    df = ingest_data()
    
    print(df['split'].unique())

    train_df = df[df['split'] == "train"]
    test_df = df[df["split"] == "test"]

    X_train, y_train = preprocess_data(train_df)
    X_test, y_test = preprocess_data(test_df)

    print(f"The training data shape: {X_train.shape}")
    print(f"The training labels: {y_train.shape}")

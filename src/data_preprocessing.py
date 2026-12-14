import numpy as np
import matplotlib.pyplot as plt

from PIL import Image, ImageOps

from src.config import IMAGE_SIZE, BATCH_SIZE, CLASS_NAMES

from src.data_ingestion import ingest_data

def preprocess_image(image):
    image = ImageOps.exif_transpose(image=image)

    image = image.convert("L")

    image = image.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    
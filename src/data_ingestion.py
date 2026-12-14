import zipfile

from src.config import ROOT, DATA, CLASS_NAMES, ARTIFACTS, IMAGE_SIZE
import pandas as pd

from PIL import Image

from pathlib import Path



def extract_data():
    zip_path = ROOT / "data" / "x_ray.zip"

    if DATA.exists():
        print("Dataset has already extracted")

    if not zip_path.exists():
        raise FileNotFoundError(zip_path)

    with zipfile.ZipFile(zip_path, mode="r") as zip_file:
        zip_file.extractall(ROOT / "data")

    print("Dataset extracted successfully..")



def ingest_data():
    extract_data()

    records = []

    for split in ["train", "test"]:
        for label, class_name in enumerate(CLASS_NAMES):
            folder = DATA / split / class_name

            if not folder.exists():
                raise FileNotFoundError(folder)

            for path in sorted(folder.iterdir()):
                if path.suffix not in [".png", "jpg", "jpeg"]:
                    continue
                try:
                    with Image.open(path) as image:
                        width, height = image.size
                        model = image.mode

                        image.load()

                    records.append({
                        "image_path": str(path),
                        "image_name": path.name,
                        "split": split,
                        "class_name": class_name,
                        "label": label,
                        "width": width, 
                        "height": height,

                    })
                except Exception as error:
                    print(f"Invalid image: {path}")
                    print(f"Error: {error}")
    return pd.DataFrame(records)


if __name__ == "__main__":
    df = ingest_data()

    print(f"\nFirst 5 records")
    print(df.head())

    print(f"\nImage dimensions")
    print(df[["width", "height"]].describe())
            

            







import json
import tensorflow as tf 
from src.config import ARTIFACTS, MODEL_PATH, HISTORY_PATH, BATCH_SIZE, EPOCHS, PATIENCE

from src.data_split import split_data
from src.data_ingestion import ingest_data
from src.data_preprocessing import preprocess_data
from src.model import build_model


def train_model():
    # load the dataset 
    X_train, X_val, X_test, y_train, y_val, y_test = split_data()
    model = build_model()

    model.summary()

    # early stopping
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=PATIENCE,
        restore_best_weights=True
    )

    # training the model 
    # history = model.fit(X_train, y_train, (X_val, y_val), BATCH_SIZE, EPOCHS,[early_stopping])
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        callbacks=[early_stopping],
    )

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_PATH)


    with open(HISTORY_PATH, mode="w") as file:
        json.dump(history.history, file, indent=4)

    print(f"\nModel saved to: {MODEL_PATH}")
    print(f"\nHistory saved to: {HISTORY_PATH}")


if __name__ == "__main__":
    train_model()



